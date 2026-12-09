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
