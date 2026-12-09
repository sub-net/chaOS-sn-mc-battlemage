//! RGBA image conversion, premultiplied Lanczos downsample, and RGB part-mask post-processing.

use std::io::Cursor;

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage, imageops::FilterType};

/// Decode PNG/JPEG/WebP bytes to an `RgbaImage`.
pub fn decode_rgba(bytes: &[u8]) -> Result<RgbaImage, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("decode image: {e}"))?;
    Ok(img.to_rgba8())
}

/// Encode `RgbaImage` as lossless PNG bytes.
pub fn encode_rgba_png(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut out, ImageFormat::Png)
        .map_err(|e| format!("encode png: {e}"))?;
    Ok(out.into_inner())
}

/// Convert `RgbaImage` (resized to `(w, h)`) into NCHW `[4, h, w]` F32 in `[-1.0, 1.0]`.
/// If `opaque_on_grey` is true, composites transparent pixels over neutral `#808080` with `A = 1.0`.
pub fn rgba_to_nchw_f32(img: &RgbaImage, w: u32, h: u32, opaque_on_bg: Option<[u8; 3]>) -> Vec<f32> {
    let resized = if img.width() == w && img.height() == h {
        img.clone()
    } else {
        image::imageops::resize(img, w, h, FilterType::Lanczos3)
    };
    let hw = (w * h) as usize;
    let mut out = vec![0.0f32; 4 * hw];
    for y in 0..h {
        for x in 0..w {
            let px = resized.get_pixel(x, y).0;
            let idx = (y * w + x) as usize;
            let (r, g, b, a) = if let Some(bg) = opaque_on_bg {
                let af = px[3] as f32 / 255.0;
                (
                    (px[0] as f32 * af + bg[0] as f32 * (1.0 - af)) / 255.0,
                    (px[1] as f32 * af + bg[1] as f32 * (1.0 - af)) / 255.0,
                    (px[2] as f32 * af + bg[2] as f32 * (1.0 - af)) / 255.0,
                    1.0f32,
                )
            } else {
                (
                    px[0] as f32 / 255.0,
                    px[1] as f32 / 255.0,
                    px[2] as f32 / 255.0,
                    px[3] as f32 / 255.0,
                )
            };
            out[0 * hw + idx] = r * 2.0 - 1.0;
            out[1 * hw + idx] = g * 2.0 - 1.0;
            out[2 * hw + idx] = b * 2.0 - 1.0;
            out[3 * hw + idx] = a * 2.0 - 1.0;
        }
    }
    out
}

/// Convert decoded AlphaVAE NCHW `[4, h, w]` F32 (`[-1, 1]`) -> straight 32-bit `RgbaImage`.
pub fn nchw_f32_to_rgba(buf: &[f32], w: u32, h: u32) -> RgbaImage {
    let hw = (w * h) as usize;
    let mut img = RgbaImage::new(w, h);
    let to_u8 = |v: f32| -> u8 { ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8 };
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let r = to_u8(buf[0 * hw + idx]);
            let g = to_u8(buf[1 * hw + idx]);
            let b = to_u8(buf[2 * hw + idx]);
            let a = to_u8(buf[3 * hw + idx]);
            // Clamp soft background mist (< 7% opacity) cleanly to 0 for halo-free alpha=0 edges.
            let a_clean = if a < 18 { 0 } else { a };
            img.put_pixel(x, y, Rgba([r, g, b, a_clean]));
        }
    }
    img
}

/// Build a solid background plate matching the border median of a generated Stage-1 icon
/// for Stage-2 `extract_4b` (`[composite, bg_plate] -> native RGBA`).
pub fn estimate_border_plate(img: &RgbaImage) -> RgbaImage {
    let w = img.width();
    let h = img.height();
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let m = (w.min(h) / 16).max(4);
    for y in 0..m {
        for x in 0..m {
            for &(px, py) in &[
                (x, y),
                (w - 1 - x, y),
                (x, h - 1 - y),
                (w - 1 - x, h - 1 - y),
            ] {
                let p = img.get_pixel(px, py).0;
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    let bg = Rgba([rs[mid], gs[mid], bs[mid], 255]);
    RgbaImage::from_pixel(w, h, bg)
}

/// Tight-crop to non-zero alpha with `pad_frac` (0.06 = 6%) padding and premultiplied-alpha
/// Lanczos3 downsample to `size x size` straight RGBA (eliminates dark/white edge halos).
pub fn tight_crop_premul_lanczos(img: &RgbaImage, size: u32, pad_frac: f32) -> RgbaImage {
    let w = img.width();
    let h = img.height();
    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y).0[3] > 20 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return image::imageops::resize(img, size, size, FilterType::Lanczos3);
    }

    let cw = x1 - x0;
    let ch = y1 - y0;
    let inner = ((size as f32) * (1.0 - 2.0 * pad_frac)).round().max(1.0);
    let scale = (inner / cw as f32).min(inner / ch as f32);
    let nw = ((cw as f32) * scale).round().max(1.0) as u32;
    let nh = ((ch as f32) * scale).round().max(1.0) as u32;

    // Premultiply RGB by A before Lanczos3 so transparent background RGB never bleeds into edges.
    let mut premul = RgbaImage::new(cw, ch);
    for y in 0..ch {
        for x in 0..cw {
            let p = img.get_pixel(x0 + x, y0 + y).0;
            let a = p[3] as f32 / 255.0;
            premul.put_pixel(
                x,
                y,
                Rgba([
                    (p[0] as f32 * a).round() as u8,
                    (p[1] as f32 * a).round() as u8,
                    (p[2] as f32 * a).round() as u8,
                    p[3],
                ]),
            );
        }
    }

    let resized = image::imageops::resize(&premul, nw, nh, FilterType::Lanczos3);
    let mut canvas = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
    let ox = (size - nw) / 2;
    let oy = (size - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            let p = resized.get_pixel(x, y).0;
            let a = p[3];
            if a < 4 {
                canvas.put_pixel(ox + x, oy + y, Rgba([0, 0, 0, 0]));
            } else {
                let af = a as f32 / 255.0;
                let r = ((p[0] as f32 / af).clamp(0.0, 255.0)).round() as u8;
                let g = ((p[1] as f32 / af).clamp(0.0, 255.0)).round() as u8;
                let b = ((p[2] as f32 / af).clamp(0.0, 255.0)).round() as u8;
                canvas.put_pixel(ox + x, oy + y, Rgba([r, g, b, a]));
            }
        }
    }
    canvas
}

/// Refine a FLUX.2 RGB semantic part-mask render against the exact input base icon's alpha
/// so pixels match 1:1, foreground sums cleanly to `(R, G, B)`, and background is `(0, 0, 0, 255)`.
/// When `swap_rb` is true, maps rendered BLUE -> output R (primary metal) and rendered RED -> output B (wood/grip).
pub fn refine_rgb_part_mask(base_icon: &RgbaImage, seg_render: &RgbaImage, swap_rb: bool) -> RgbaImage {
    let w = base_icon.width();
    let h = base_icon.height();
    let seg = if seg_render.width() == w && seg_render.height() == h {
        seg_render.clone()
    } else {
        image::imageops::resize(seg_render, w, h, FilterType::Lanczos3)
    };

    // First pass: extract raw dominant channel weights on foreground pixels
    let mut raw = vec![[0.0f32; 3]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let ba = base_icon.get_pixel(x, y).0[3];
            if ba < 12 {
                continue;
            }
            let s = seg.get_pixel(x, y).0;
            let (r, g, b) = if swap_rb {
                (s[2] as f32, s[1] as f32, s[0] as f32)
            } else {
                (s[0] as f32, s[1] as f32, s[2] as f32)
            };
            let min_c = r.min(g).min(b);
            // Subtract neutral grey floor so desaturated smudges don't pollute all 3 channels
            let cr = (r - min_c).max(0.0);
            let cg = (g - min_c).max(0.0);
            let cb = (b - min_c).max(0.0);
            let sum = cr + cg + cb;
            if sum > 18.0 {
                // Soft sharpen with gamma 1.5 for crisp transitions without jagged aliasing
                let wr = (cr / sum).powf(1.5);
                let wg = (cg / sum).powf(1.5);
                let wb = (cb / sum).powf(1.5);
                let ws = wr + wg + wb;
                raw[idx] = [wr / ws, wg / ws, wb / ws];
            } else {
                // Fallback: will be filled from nearest labeled foreground neighbor in pass 2
                raw[idx] = [-1.0, 0.0, 0.0];
            }
        }
    }

    // Second pass: fill any unlabeled foreground fringe pixels from 5x5 neighborhood
    let mut out = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255]));
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let ba = base_icon.get_pixel(x, y).0[3];
            if ba < 12 {
                continue;
            }
            let mut w3 = raw[idx];
            if w3[0] < 0.0 {
                let mut acc = [0.0f32; 3];
                for dy in -4i32..=4 {
                    for dx in -4i32..=4 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && ny >= 0 && (nx as u32) < w && (ny as u32) < h {
                            let nw = raw[(ny as u32 * w + nx as u32) as usize];
                            if nw[0] >= 0.0 {
                                let d2 = (dx * dx + dy * dy).max(1) as f32;
                                acc[0] += nw[0] / d2;
                                acc[1] += nw[1] / d2;
                                acc[2] += nw[2] / d2;
                            }
                        }
                    }
                }
                let s = acc[0] + acc[1] + acc[2];
                if s > 0.0 {
                    w3 = [acc[0] / s, acc[1] / s, acc[2] / s];
                } else {
                    // Default primary metal if completely ambiguous
                    w3 = [1.0, 0.0, 0.0];
                }
            }
            let af = ba as f32 / 255.0;
            out.put_pixel(
                x,
                y,
                Rgba([
                    (w3[0] * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    (w3[1] * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    (w3[2] * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    out
}

/// Convert `ConceptAttention` (`arxiv:2502.04320`) latent saliency scores `[hp*wp, concept_len]`
/// into a crisp 1:1 RGB part mask (`R`, `G`, `B`) aligned to `base_icon` via foreground
/// z-score standardization + softmax + color-guided joint bilateral upsampling.
pub fn concept_scores_to_rgb_mask(
    base_icon: &RgbaImage,
    scores: &[f32],
    concept_len: usize,
    spans: &[(usize, usize)],
    hp: u32,
    wp: u32,
) -> RgbaImage {
    let w = base_icon.width();
    let h = base_icon.height();
    let np = (hp * wp) as usize;
    if np == 0 || concept_len == 0 || spans.len() < 3 || scores.len() < np * concept_len {
        return RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255]));
    }

    let mut patch_fg = vec![0.0f32; np];
    let mut patch_rgb = vec![[0.0f32; 3]; np];
    for py in 0..hp {
        let y0 = (py * h) / hp;
        let y1 = (((py + 1) * h) / hp).max(y0 + 1).min(h);
        for px in 0..wp {
            let x0 = (px * w) / wp;
            let x1 = (((px + 1) * w) / wp).max(x0 + 1).min(w);
            let mut fg_cnt = 0.0f32;
            let mut tot_cnt = 0.0f32;
            let mut rgb = [0.0f32; 3];
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = base_icon.get_pixel(x, y).0;
                    tot_cnt += 1.0;
                    if p[3] >= 18 {
                        let a = p[3] as f32 / 255.0;
                        fg_cnt += a;
                        rgb[0] += p[0] as f32 * a;
                        rgb[1] += p[1] as f32 * a;
                        rgb[2] += p[2] as f32 * a;
                    }
                }
            }
            let idx = (py * wp + px) as usize;
            patch_fg[idx] = if tot_cnt > 0.0 { fg_cnt / tot_cnt } else { 0.0 };
            if fg_cnt > 0.0 {
                patch_rgb[idx] = [rgb[0] / fg_cnt, rgb[1] / fg_cnt, rgb[2] / fg_cnt];
            }
        }
    }

    let mut raw = vec![[0.0f32; 3]; np];
    for p in 0..np {
        let row = &scores[p * concept_len..(p + 1) * concept_len];
        for c in 0..3 {
            let (s, e) = spans[c];
            if e > s && e <= concept_len {
                let sum: f32 = row[s..e].iter().copied().sum();
                raw[p][c] = sum / ((e - s) as f32);
            }
        }
    }

    let mut mean = [0.0f32; 3];
    let mut wsum = 0.0f32;
    for p in 0..np {
        let wf = patch_fg[p];
        if wf > 0.05 {
            wsum += wf;
            for c in 0..3 {
                mean[c] += wf * raw[p][c];
            }
        }
    }
    if wsum > 0.0 {
        for c in 0..3 {
            mean[c] /= wsum;
        }
    }
    let mut var = [0.0f32; 3];
    for p in 0..np {
        let wf = patch_fg[p];
        if wf > 0.05 {
            for c in 0..3 {
                let d = raw[p][c] - mean[c];
                var[c] += wf * d * d;
            }
        }
    }
    let std = [
        (var[0] / wsum.max(1e-4)).sqrt().max(1e-3),
        (var[1] / wsum.max(1e-4)).sqrt().max(1e-3),
        (var[2] / wsum.max(1e-4)).sqrt().max(1e-3),
    ];

    // Use shared pooled scale across R/G/B so sparse secondary fittings (G) do not get inflated
    let pooled_std = ((std[0] * std[0] + std[1] * std[1] + std[2] * std[2]) / 3.0)
        .sqrt()
        .max(1e-3);
    let temp = 2.0f32;
    let mut probs = vec![[0.0f32; 3]; np];
    for p in 0..np {
        let z0 = ((raw[p][0] - mean[0]) / pooled_std) * temp;
        let z1 = (((raw[p][1] - mean[1]) / pooled_std) - 0.35) * temp;
        let z2 = ((raw[p][2] - mean[2]) / pooled_std) * temp;
        let m = z0.max(z1).max(z2);
        let e0 = (z0 - m).exp();
        let e1 = (z1 - m).exp();
        let e2 = (z2 - m).exp();
        let es = e0 + e1 + e2;
        probs[p] = [e0 / es, e1 / es, e2 / es];
    }

    let mut out = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255]));
    let inv_2s2 = 1.0f32 / (2.0 * 0.90 * 0.90);
    let inv_2c2 = 1.0f32 / (2.0 * 32.0 * 32.0);

    for y in 0..h {
        let fy = (y as f32 + 0.5) * (hp as f32) / (h as f32) - 0.5;
        let cy = fy.round() as i32;
        for x in 0..w {
            let bp = base_icon.get_pixel(x, y).0;
            if bp[3] < 18 {
                continue;
            }
            let fx = (x as f32 + 0.5) * (wp as f32) / (w as f32) - 0.5;
            let cx = fx.round() as i32;
            let pr = bp[0] as f32;
            let pg = bp[1] as f32;
            let pb = bp[2] as f32;

            let mut acc = [0.0f32; 3];
            let mut wtot = 0.0f32;
            for dy in -1i32..=1 {
                let py = cy + dy;
                if py < 0 || py >= hp as i32 {
                    continue;
                }
                for dx in -1i32..=1 {
                    let px = cx + dx;
                    if px < 0 || px >= wp as i32 {
                        continue;
                    }
                    let idx = (py as u32 * wp + px as u32) as usize;
                    let fg = patch_fg[idx];
                    if fg < 0.02 {
                        continue;
                    }
                    let dxs = px as f32 - fx;
                    let dys = py as f32 - fy;
                    let ds2 = dxs * dxs + dys * dys;
                    let dr = pr - patch_rgb[idx][0];
                    let dg = pg - patch_rgb[idx][1];
                    let db = pb - patch_rgb[idx][2];
                    let dc2 = dr * dr + dg * dg + db * db;
                    let wt = fg * (-ds2 * inv_2s2 - dc2 * inv_2c2).exp();
                    acc[0] += wt * probs[idx][0];
                    acc[1] += wt * probs[idx][1];
                    acc[2] += wt * probs[idx][2];
                    wtot += wt;
                }
            }
            let mut w3 = if wtot > 1e-6 {
                [acc[0] / wtot, acc[1] / wtot, acc[2] / wtot]
            } else {
                let ix = (cx.clamp(0, wp as i32 - 1) as u32) as usize;
                let iy = (cy.clamp(0, hp as i32 - 1) as u32) as usize;
                probs[iy * (wp as usize) + ix]
            };
            w3 = [w3[0].powf(1.35), w3[1].powf(1.35), w3[2].powf(1.35)];
            let ws = (w3[0] + w3[1] + w3[2]).max(1e-6);
            let af = bp[3] as f32 / 255.0;
            out.put_pixel(
                x,
                y,
                Rgba([
                    ((w3[0] / ws) * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((w3[1] / ws) * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((w3[2] / ws) * af * 255.0).round().clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    out
}
