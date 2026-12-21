//! Linux IPv6 HTTP/PNG host proxy for `b70-icon-unikernel` (`FLUX.2-klein-base-4B + AlphaVAE`).
//!
//! Routes (IPv6-first `[::]:8475`):
//!   - `GET  /healthz`          -> JSON `{ gpu, vram_used_mib, vram_total_mib, model, ready }`
//!   - `POST /v1/icon/generate` -> JSON or multipart `{ prompt, negative_prompt, style_anchor_png,
//!                                 silhouette_ref_png?, cfg_scale, steps, seed, width, height,
//!                                 extract_rgba?, downsample_128? }` -> `image/png` + headers
//!   - `POST /v1/icon/mask`     -> `image/png` or JSON/multipart -> `128x128` (or input size) RGB mask PNG

mod image_ops;
mod ipc;
mod schedule;
mod tokenizer;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chaos_ipc::GuestState;
use serde::Deserialize;

use crate::image_ops::{
    concept_scores_to_rgb_mask, decode_rgba, encode_rgba_png, estimate_border_plate,
    nchw_f32_to_rgba, refine_rgb_part_mask, rgba_to_nchw_f32, tight_crop_premul_lanczos,
};
use crate::ipc::{DenoiseOptions, ShmClient};
use crate::schedule::{
    build_rope_4d, build_sigmas, build_timestep_projs_bf16, sample_gaussian_noise,
};
use crate::tokenizer::Qwen3Tokenizer;

const MODEL_NAME: &str = "flux2-klein-base-4b-rgba";
const DEFAULT_GPU_LABEL: &str = "Arc Pro B70";
const DEFAULT_NEG_PROMPT: &str = "magic glow, glowing runes, fire, frost, ice, venom, sparkles, floating particles, neon, black comic outline, smooth digital airbrush, glossy 3D CGI, solid background, white background, black background, drop shadow, border, frame, text, letters, watermark, cropped";

struct AppState {
    shm: Mutex<ShmClient>,
    tok: Qwen3Tokenizer,
    gpu_label: String,
}

#[derive(Deserialize)]
struct GenerateReq {
    prompt: String,
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    style_anchor_png: Option<String>,
    #[serde(default)]
    silhouette_ref_png: Option<String>,
    #[serde(default = "default_cfg")]
    cfg_scale: f32,
    #[serde(default = "default_steps")]
    steps: u32,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_size")]
    width: u32,
    #[serde(default = "default_size")]
    height: u32,
    #[serde(default = "default_true")]
    extract_rgba: bool,
    #[serde(default)]
    downsample_128: bool,
    #[serde(default = "default_true")]
    cfg_zero_star: bool,
    #[serde(default = "default_true")]
    apg: bool,
    #[serde(default = "default_apg_eta")]
    apg_eta: f32,
    #[serde(default = "default_true")]
    limited_cfg: bool,
    #[serde(default = "default_true")]
    hicache: bool,
    #[serde(default = "default_cache_interval")]
    cache_interval: u32,
    #[serde(default = "default_true")]
    use_int8: bool,
}

#[derive(Deserialize)]
struct MaskReq {
    image_png: String,
    #[serde(default)]
    part_labels: Option<PartLabels>,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_mask_steps")]
    steps: u32,
    #[serde(default = "default_cfg")]
    cfg_scale: f32,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default = "default_true")]
    use_int8: bool,
}

#[derive(Deserialize, Default)]
struct PartLabels {
    #[serde(default)]
    r: Option<String>,
    #[serde(default)]
    g: Option<String>,
    #[serde(default)]
    b: Option<String>,
}

fn default_cfg() -> f32 { 4.0 }
fn default_steps() -> u32 { 20 }
fn default_mask_steps() -> u32 { 16 }
fn default_seed() -> u64 { 42 }
fn default_size() -> u32 { 512 }
fn default_true() -> bool { true }
fn default_apg_eta() -> f32 { 0.5 }
fn default_cache_interval() -> u32 { 2 }

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let s = s.strip_prefix("data:image/png;base64,").unwrap_or(s);
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {b}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn parse_multipart<'a>(body: &'a [u8], boundary: &str) -> HashMap<String, &'a [u8]> {
    let mut parts = HashMap::new();
    let delim = format!("--{boundary}");
    let dbytes = delim.as_bytes();
    let mut pos = 0;
    while let Some(rel) = body[pos..].windows(dbytes.len()).position(|w| w == dbytes) {
        let start = pos + rel + dbytes.len();
        if start + 2 > body.len() || &body[start..start + 2] == b"--" {
            break;
        }
        let header_start = if &body[start..start + 2] == b"\r\n" {
            start + 2
        } else {
            start
        };
        let Some(hdr_end_rel) = body[header_start..].windows(4).position(|w| w == b"\r\n\r\n") else {
            break;
        };
        let hdr_bytes = &body[header_start..header_start + hdr_end_rel];
        let val_start = header_start + hdr_end_rel + 4;
        let Some(next_rel) = body[val_start..].windows(dbytes.len()).position(|w| w == dbytes) else {
            break;
        };
        let mut val_end = val_start + next_rel;
        if val_end >= 2 && &body[val_end - 2..val_end] == b"\r\n" {
            val_end -= 2;
        }
        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        if let Some(name_idx) = hdr_str.find("name=\"") {
            let rest = &hdr_str[name_idx + 6..];
            if let Some(end_q) = rest.find('"') {
                parts.insert(rest[..end_q].to_string(), &body[val_start..val_end]);
            }
        }
        pos = val_start + next_rel;
    }
    parts
}

fn write_http(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) {
    let mut hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// Run one full FLUX.2 pass (encode pos/neg text + encode refs + denoise + AlphaVAE decode).
#[allow(clippy::too_many_arguments)]
fn run_flux2_pass(
    shm: &mut ShmClient,
    tok: &Qwen3Tokenizer,
    prompt: &str,
    neg_prompt: &str,
    refs: &[image::RgbaImage],
    width: u32,
    height: u32,
    steps: u32,
    cfg_scale: f32,
    seed: u64,
    opts: DenoiseOptions,
) -> Result<(image::RgbaImage, u32, u32, u32), String> {
    let w = (width / 16).max(4) * 16;
    let h = (height / 16).max(4) * 16;
    let hp = h / 16;
    let wp = w / 16;
    let do_cfg = cfg_scale > 1.001;
    let mut opts = opts;
    opts.do_cfg = do_cfg;

    // 1. Encode positive prompt (and negative prompt if CFG enabled)
    let (pos_ids, pos_len) = tok.encode_flux2_prompt(prompt);
    let pos_emb = tok.lookup_embeddings(&pos_ids)?;
    shm.encode_text(0, pos_len, &pos_emb)?;

    if do_cfg {
        let (neg_ids, neg_len) = tok.encode_flux2_prompt(neg_prompt);
        let neg_emb = tok.lookup_embeddings(&neg_ids)?;
        shm.encode_text(1, neg_len, &neg_emb)?;
    }

    // 2. Encode reference images through AlphaVAE
    let mut ref_shapes = Vec::with_capacity(refs.len());
    for (i, rim) in refs.iter().enumerate() {
        let nchw = rgba_to_nchw_f32(rim, w, h, None);
        shm.vae_encode_ref(i as u32, w, h, &nchw)?;
        ref_shapes.push((hp, wp));
    }

    // 3. Build schedule, 4D RoPE, timestep projections, and seeded noise
    let s_noise = (hp * wp) as usize;
    let sigmas = build_sigmas(s_noise, steps as usize);
    let t_projs = build_timestep_projs_bf16(&sigmas);
    let (rope_cos, rope_sin) = build_rope_4d(hp, wp, &ref_shapes);
    let noise = sample_gaussian_noise(s_noise * 128, seed);

    let res = shm.denoise_and_decode(
        w,
        h,
        steps,
        refs.len() as u32,
        cfg_scale,
        opts,
        &noise,
        &rope_cos,
        &rope_sin,
        &sigmas,
        &t_projs,
    )?;

    Ok((
        nchw_f32_to_rgba(&res.rgba_f32, w, h),
        res.gpu_ms,
        res.full_dit_calls,
        res.cached_dit_calls,
    ))
}

fn handle_generate(state: &AppState, ct: &str, body: &[u8]) -> Result<(Vec<u8>, u64, u32, u32, u32), String> {
    let t0 = Instant::now();
    let (
        prompt,
        neg_prompt,
        style_ref,
        sil_ref,
        cfg_scale,
        steps,
        seed,
        width,
        height,
        extract_rgba,
        downsample_128,
        cfg_zero_star,
        apg,
        apg_eta,
        limited_cfg,
        hicache,
        cache_interval,
        use_int8,
    ) = if ct.starts_with("multipart/form-data") {
            let boundary = ct
                .split("boundary=")
                .nth(1)
                .map(|s| s.trim().trim_matches('"'))
                .ok_or("missing multipart boundary")?;
            let parts = parse_multipart(body, boundary);
            let get_str = |k: &str| parts.get(k).map(|b| String::from_utf8_lossy(b).trim().to_string());
            let get_bool = |k: &str, def: bool| {
                get_str(k).map(|s| s != "false" && s != "0").unwrap_or(def)
            };
            let prompt = get_str("prompt").ok_or("missing prompt")?;
            let neg = get_str("negative_prompt").unwrap_or_else(|| DEFAULT_NEG_PROMPT.to_string());
            let style = match parts.get("style_anchor_png") {
                Some(b) if !b.is_empty() => Some(decode_rgba(b)?),
                _ => None,
            };
            let sil = match parts.get("silhouette_ref_png") {
                Some(b) if !b.is_empty() => Some(decode_rgba(b)?),
                _ => None,
            };
            let cfg = get_str("cfg_scale").and_then(|s| s.parse().ok()).unwrap_or(4.0);
            let steps = get_str("steps").and_then(|s| s.parse().ok()).unwrap_or(20);
            let seed = get_str("seed").and_then(|s| s.parse().ok()).unwrap_or(42);
            let width = get_str("width").and_then(|s| s.parse().ok()).unwrap_or(512);
            let height = get_str("height").and_then(|s| s.parse().ok()).unwrap_or(512);
            let ext = get_bool("extract_rgba", true);
            let ds = get_bool("downsample_128", false);
            let cz = get_bool("cfg_zero_star", true);
            let ap = get_bool("apg", true);
            let eta = get_str("apg_eta").and_then(|s| s.parse().ok()).unwrap_or(0.5);
            let lc = get_bool("limited_cfg", true);
            let hc = get_bool("hicache", true);
            let ci = get_str("cache_interval").and_then(|s| s.parse().ok()).unwrap_or(2);
            let i8 = get_bool("use_int8", true);
            (prompt, neg, style, sil, cfg, steps, seed, width, height, ext, ds, cz, ap, eta, lc, hc, ci, i8)
        } else {
            let req: GenerateReq =
                serde_json::from_slice(body).map_err(|e| format!("parse JSON: {e}"))?;
            let neg = req
                .negative_prompt
                .unwrap_or_else(|| DEFAULT_NEG_PROMPT.to_string());
            let style = match req.style_anchor_png {
                Some(s) if !s.is_empty() => Some(decode_rgba(&b64_decode(&s)?)?),
                _ => None,
            };
            let sil = match req.silhouette_ref_png {
                Some(s) if !s.is_empty() => Some(decode_rgba(&b64_decode(&s)?)?),
                _ => None,
            };
            (
                req.prompt,
                neg,
                style,
                sil,
                req.cfg_scale,
                req.steps,
                req.seed,
                req.width,
                req.height,
                req.extract_rgba,
                req.downsample_128,
                req.cfg_zero_star,
                req.apg,
                req.apg_eta,
                req.limited_cfg,
                req.hicache,
                req.cache_interval,
                req.use_int8,
            )
        };

    let mut refs = Vec::new();
    if let Some(sil) = sil_ref {
        refs.push(sil);
    }
    if let Some(st) = style_ref {
        refs.push(st);
    }

    let mut shm = state.shm.lock().map_err(|_| "shm mutex poisoned")?;

    // Stage 1: Undistilled FLUX.2-klein-base-4B with CFG-Zero* + APG + Limited-Interval CFG + HiCache
    let s1_opts = DenoiseOptions {
        use_lora: false,
        use_int8,
        do_cfg: cfg_scale > 1.001,
        cfg_zero_star,
        use_apg: apg,
        apg_eta,
        limited_cfg,
        use_hicache: hicache,
        cache_interval,
        concept_len: 0,
    };
    let (stage1_img, _ms1, full1, cached1) = run_flux2_pass(
        &mut shm,
        &state.tok,
        &prompt,
        &neg_prompt,
        &refs,
        width,
        height,
        steps,
        cfg_scale,
        seed,
        s1_opts,
    )?;

    // Stage 2: Native straight 32-bit RGBA via 6-step pre-merged extract_4b LoRA + AlphaVAE
    let mut full_total = full1;
    let mut cached_total = cached1;
    let mut final_img = if extract_rgba {
        let plate = estimate_border_plate(&stage1_img);
        let comp = image::RgbaImage::from_fn(stage1_img.width(), stage1_img.height(), |x, y| {
            let p = stage1_img.get_pixel(x, y).0;
            image::Rgba([p[0], p[1], p[2], 255])
        });
        let s2_opts = DenoiseOptions {
            use_lora: true,
            use_int8,
            do_cfg: true,
            cfg_zero_star: false,
            use_apg: false,
            apg_eta: 1.0,
            limited_cfg: true,
            use_hicache: false,
            cache_interval: 1,
            concept_len: 0,
        };
        let (rgba_img, _ms2, full2, cached2) = run_flux2_pass(
            &mut shm,
            &state.tok,
            "Foreground",
            "",
            &[comp, plate],
            width,
            height,
            6,
            4.0,
            seed,
            s2_opts,
        )?;
        full_total += full2;
        cached_total += cached2;
        rgba_img
    } else {
        stage1_img
    };

    drop(shm);

    if downsample_128 {
        final_img = tight_crop_premul_lanczos(&final_img, 128, 0.06);
    }

    let png = encode_rgba_png(&final_img)?;
    let elapsed_ms = t0.elapsed().as_millis() as u32;
    Ok((png, seed, elapsed_ms, full_total, cached_total))
}

fn handle_mask(state: &AppState, ct: &str, body: &[u8]) -> Result<(Vec<u8>, u32, &'static str), String> {
    let t0 = Instant::now();
    let (base_img, labels, seed, steps, cfg_scale, mode_str, use_int8) = if ct.starts_with("image/png") {
        (decode_rgba(body)?, PartLabels::default(), 42u64, 16u32, 4.0f32, "edit".to_string(), true)
    } else if ct.starts_with("multipart/form-data") {
        let boundary = ct
            .split("boundary=")
            .nth(1)
            .map(|s| s.trim().trim_matches('"'))
            .ok_or("missing multipart boundary")?;
        let parts = parse_multipart(body, boundary);
        let img_bytes = parts
            .get("image")
            .or_else(|| parts.get("image_png"))
            .ok_or("missing image field")?;
        let labels = parts
            .get("part_labels")
            .and_then(|b| serde_json::from_slice::<PartLabels>(b).ok())
            .unwrap_or_default();
        let mode = parts
            .get("mode")
            .map(|b| String::from_utf8_lossy(b).trim().to_string())
            .unwrap_or_else(|| "edit".to_string());
        let i8 = parts
            .get("use_int8")
            .map(|b| {
                let s = String::from_utf8_lossy(b).trim().to_string();
                s != "false" && s != "0"
            })
            .unwrap_or(true);
        (decode_rgba(img_bytes)?, labels, 42u64, 16u32, 4.0f32, mode, i8)
    } else {
        let req: MaskReq = serde_json::from_slice(body).map_err(|e| format!("parse JSON: {e}"))?;
        let img = decode_rgba(&b64_decode(&req.image_png)?)?;
        (
            img,
            req.part_labels.unwrap_or_default(),
            req.seed,
            req.steps,
            req.cfg_scale,
            req.mode.unwrap_or_else(|| "edit".to_string()),
            req.use_int8,
        )
    };

    let r_lbl = labels
        .r
        .as_deref()
        .unwrap_or("forged steel blade, hammer head, mace head, axe head, pick head, spikes, pommel, central shield boss");
    let g_lbl = labels
        .g
        .as_deref()
        .unwrap_or("metal fittings, crossguard, collar, ferrule, binding bands, rivets, outer shield rim");
    let b_lbl = labels
        .b
        .as_deref()
        .unwrap_or("wooden shaft, wooden handle, leather grip wrap, wooden shield planks");

    let mut shm = state.shm.lock().map_err(|_| "shm mutex poisoned")?;

    let (mask_img, used_mode) = if mode_str == "edit" {
        let seg_prompt = format!(
            "Exact pixel-aligned flat 3-color semantic segmentation mask of the object in image 1 on a pure solid black #000000 background. Keep the EXACT identical silhouette and pixel alignment. Paint ALL metal parts ({r_lbl}) in flat pure solid bright BLUE (#0000FF). Paint ONLY the {g_lbl} in flat pure solid bright GREEN (#00FF00). Paint ALL wooden and leather parts ({b_lbl}) in flat pure solid bright RED (#FF0000). Completely flat unshaded 3-color segmentation mask, zero lighting, zero texture, zero shading, zero gradients."
        );
        let seg_neg = "shading, highlights, shadows, oil paint texture, realistic lighting, gradients, grey, white background, shifted silhouette, extra parts, blur, glow, text";
        let comp_512 = {
            let nchw = rgba_to_nchw_f32(&base_img, 512, 512, Some([16, 16, 16]));
            nchw_f32_to_rgba(&nchw, 512, 512)
        };
        let edit_opts = DenoiseOptions {
            use_lora: false,
            use_int8,
            do_cfg: cfg_scale > 1.001,
            cfg_zero_star: true,
            use_apg: false,
            apg_eta: 1.0,
            limited_cfg: true,
            use_hicache: true,
            cache_interval: 2,
            concept_len: 0,
        };
        let (seg_512, _gpu_ms, _, _) = run_flux2_pass(
            &mut shm,
            &state.tok,
            &seg_prompt,
            seg_neg,
            &[comp_512],
            512,
            512,
            steps,
            cfg_scale,
            seed,
            edit_opts,
        )?;
        (refine_rgb_part_mask(&base_img, &seg_512, true), "edit")
    } else {
        // Fast ConceptAttention (`arxiv:2502.04320`) output-space probe (~1.05 s)
        let w = 512u32;
        let h = 512u32;
        let hp = h / 16;
        let wp = w / 16;
        let s_noise = (hp * wp) as usize;

        let (pos_ids, pos_len) = state
            .tok
            .encode_flux2_prompt("hand-painted oil medieval weapon or shield game item icon");
        let pos_emb = state.tok.lookup_embeddings(&pos_ids)?;
        shm.encode_text(0, pos_len, &pos_emb)?;

        let (c_ids, c_valid, concept_len, spans) =
            state.tok.encode_concept_groups(&[r_lbl, g_lbl, b_lbl]);
        let c_emb = state.tok.lookup_embeddings(&c_ids)?;
        shm.encode_text(2, c_valid, &c_emb)?;

        let nchw = rgba_to_nchw_f32(&base_img, w, h, Some([35, 34, 41]));
        shm.vae_encode_ref(0, w, h, &nchw)?;

        let probe_sigmas = [0.25f32, 0.45f32];
        let sig_with_term = [0.25f32, 0.45f32, 0.0f32];
        let t_projs = build_timestep_projs_bf16(&sig_with_term);
        let (rope_cos, rope_sin) = build_rope_4d(hp, wp, &[]);
        let noise = sample_gaussian_noise(s_noise * 128, seed);

        let (scores, _gpu_ms) = shm.concept_probe(
            w,
            h,
            concept_len,
            &noise,
            &rope_cos,
            &rope_sin,
            &probe_sigmas,
            &t_projs,
        )?;
        (
            concept_scores_to_rgb_mask(&base_img, &scores, concept_len as usize, &spans, hp, wp),
            "concept",
        )
    };
    drop(shm);

    let png = encode_rgba_png(&mask_img)?;
    Ok((png, t0.elapsed().as_millis() as u32, used_mode))
}

fn handle_client(mut stream: TcpStream, state: &AppState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_length: usize = 0;
    let mut content_type = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse().unwrap_or(0);
            } else if kl == "content-type" {
                content_type = vl.to_string();
            }
        }
    }

    if content_length > 64 * 1024 * 1024 {
        write_http(&mut stream, "413 Payload Too Large", "application/json", &[], b"{\"error\":\"body > 64 MiB\"}");
        return;
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        write_http(&mut stream, "400 Bad Request", "application/json", &[], b"{\"error\":\"truncated body\"}");
        return;
    }

    match (method, path) {
        ("GET", "/healthz") => {
            let res = state.shm.lock().map_err(|_| "mutex".to_string()).and_then(|mut s| s.health());
            match res {
                Ok(h) => {
                    let gpu_json = serde_json::to_string(&state.gpu_label).unwrap_or_else(|_| "\"Arc Pro B70\"".to_string());
                    let json = format!(
                        "{{\"gpu\":{},\"vram_used_mib\":{},\"vram_total_mib\":{},\"model\":\"{}\",\"ready\":{},\"jobs_served\":{},\"last_inference_ms\":{}}}\n",
                        gpu_json, h.vram_used_mib, h.vram_total_mib, MODEL_NAME, h.ready, h.jobs_served, h.last_infer_ms
                    );
                    let status = if h.ready { "200 OK" } else { "503 Service Unavailable" };
                    write_http(&mut stream, status, "application/json", &[], json.as_bytes());
                }
                Err(e) => {
                    let json = format!("{{\"ready\":false,\"error\":{}}}\n", serde_json::to_string(&e).unwrap_or_default());
                    write_http(&mut stream, "503 Service Unavailable", "application/json", &[], json.as_bytes());
                }
            }
        }
        ("POST", "/v1/icon/generate") => match handle_generate(state, &content_type, &body) {
            Ok((png, seed, ms, full_dit, cached_dit)) => {
                write_http(
                    &mut stream,
                    "200 OK",
                    "image/png",
                    &[
                        ("X-Inference-Ms", ms.to_string()),
                        ("X-Seed", seed.to_string()),
                        ("X-Model", MODEL_NAME.to_string()),
                        ("X-Dit-Full", full_dit.to_string()),
                        ("X-Dit-Cached", cached_dit.to_string()),
                    ],
                    &png,
                );
            }
            Err(e) => {
                let json = format!("{{\"error\":{}}}\n", serde_json::to_string(&e).unwrap_or_default());
                write_http(&mut stream, "500 Internal Server Error", "application/json", &[], json.as_bytes());
            }
        },
        ("POST", "/v1/icon/mask") => match handle_mask(state, &content_type, &body) {
            Ok((png, ms, mode)) => {
                write_http(
                    &mut stream,
                    "200 OK",
                    "image/png",
                    &[
                        ("X-Inference-Ms", ms.to_string()),
                        ("X-Model", MODEL_NAME.to_string()),
                        ("X-Mask-Mode", mode.to_string()),
                    ],
                    &png,
                );
            }
            Err(e) => {
                let json = format!("{{\"error\":{}}}\n", serde_json::to_string(&e).unwrap_or_default());
                write_http(&mut stream, "500 Internal Server Error", "application/json", &[], json.as_bytes());
            }
        },
        _ => {
            write_http(&mut stream, "404 Not Found", "application/json", &[], b"{\"error\":\"not found\"}\n");
        }
    }
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    let shm_path = PathBuf::from(
        parse_arg(&args, "--shm").unwrap_or_else(|| "/dev/shm/chaos-b70-icon-ipc".to_string()),
    );

    match cmd {
        "status" => {
            let client = ShmClient::open(&shm_path)?;
            println!("guest_state     : {:?}", client.guest_state());
            let vram_bytes = client
                .layout()
                .header
                .gpu_vram_bytes
                .load(std::sync::atomic::Ordering::Acquire);
            println!("vram_mib        : {}", vram_bytes / (1024 * 1024));
            Ok(())
        }
        "ping" => {
            let mut client = ShmClient::open(&shm_path)?;
            let rtt = client.ping()?;
            println!("pong in {:.3} ms", rtt.as_secs_f64() * 1000.0);
            Ok(())
        }
        "shutdown" => {
            let mut client = ShmClient::open(&shm_path)?;
            client.shutdown()?;
            println!("shutdown sent");
            Ok(())
        }
        "serve" => {
            let listen = parse_arg(&args, "--listen").unwrap_or_else(|| "[::]:8475".to_string());
            let model_bin = PathBuf::from(
                parse_arg(&args, "--model-bin")
                    .unwrap_or_else(|| "/srv/ai-models/flux2-klein-b70.chaosbin".to_string()),
            );
            let embed_bin = PathBuf::from(
                parse_arg(&args, "--embed-bin")
                    .unwrap_or_else(|| "/srv/ai-models/flux2-klein-embed.bf16".to_string()),
            );
            let tok_json = PathBuf::from(
                parse_arg(&args, "--tokenizer")
                    .unwrap_or_else(|| "/srv/ai-models/flux2-klein-base-4b/tokenizer/tokenizer.json".to_string()),
            );
            let explicit_gpu_label = parse_arg(&args, "--gpu-label")
                .or_else(|| std::env::var("B70_ICON_GPU_LABEL").ok());

            eprintln!("[proxy] loading tokenizer {}", tok_json.display());
            let tok = Qwen3Tokenizer::load(&tok_json, &embed_bin)?;

            eprintln!("[proxy] opening ivshmem {}", shm_path.display());
            let mut client = ShmClient::open(&shm_path)?;
            let deadline = Instant::now() + Duration::from_secs(60);
            while client.guest_state() != GuestState::Ready {
                if Instant::now() > deadline {
                    return Err("timed out waiting for guest_state == Ready".into());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            let rtt = client.ping()?;
            let dev_id = client
                .layout()
                .header
                .gpu_device_id
                .load(std::sync::atomic::Ordering::Acquire) as u16;
            let gpu_label = explicit_gpu_label.unwrap_or_else(|| {
                match dev_id {
                    0xE211 | 0xE215 | 0xE216 => "Intel Arc Pro B60 24 GB",
                    0xE212 => "Intel Arc Pro B50 16 GB",
                    0xE20B => "Intel Arc B580 12 GB",
                    0xE20C => "Intel Arc B570 10 GB",
                    0xE223 | 0xE220 | 0xE221 | 0xE222 => "Intel Arc Pro B70 32 GB",
                    _ => DEFAULT_GPU_LABEL,
                }
                .to_string()
            });
            eprintln!(
                "[proxy] Ring-0 guest ready ({gpu_label}, dev={dev_id:#06x}, ping {:.2} ms)",
                rtt.as_secs_f64() * 1000.0
            );

            // Load weights into B70 GDDR6 VRAM unless already loaded (e.g. proxy restart)
            let h = client.health()?;
            if !h.ready {
                client.load_model(Path::new(&model_bin))?;
            } else {
                eprintln!(
                    "[proxy] weights already resident in B70 VRAM ({}/{} MiB)",
                    h.vram_used_mib, h.vram_total_mib
                );
            }

            let state = Arc::new(AppState {
                shm: Mutex::new(client),
                tok,
                gpu_label,
            });

            let listener = TcpListener::bind(&listen)?;
            eprintln!("[proxy] listening on http://{listen} (model={MODEL_NAME})");
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let st = Arc::clone(&state);
                        std::thread::spawn(move || handle_client(stream, &st));
                    }
                    Err(e) => eprintln!("[proxy] accept error: {e}"),
                }
            }
            Ok(())
        }
        _ => {
            eprintln!("Usage: chaos-b70-icon-proxy <status|ping|shutdown|serve> [--shm PATH] [--listen ADDR] [--model-bin PATH] [--embed-bin PATH] [--tokenizer PATH] [--gpu-label LABEL]");
            Ok(())
        }
    }
}
