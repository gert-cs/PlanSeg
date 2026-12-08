"""Generate README training curves from saved epoch histories and notebook logs."""
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/training_curves"


def history(path):
    return json.loads((ROOT / path).read_text())


def rows(name):
    with (OUT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def plot(filename, title, subtitle, series, ymax, ystep, xmax):
    width, height = 1000, 455
    left, right, top, bottom = 86, 36, 100, 70
    pw, ph = width - left - right, height - top - bottom
    xcoord = lambda x: left + (x - 1) / (xmax - 1) * pw
    ycoord = lambda y: top + ph - y / ymax * ph
    def txt(x, y, value, size=14, extra=""):
        return f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{html.escape(str(value))}</text>'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
           f'<title>{html.escape(title)}</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="#182638">',
           txt(left, 31, title, 22, 'font-weight="bold"'),
           txt(left, 55, subtitle, 14, 'fill="#4b5563"')]
    count = round(ymax / ystep)
    for n in range(count + 1):
        value = n * ystep
        y = ycoord(value)
        out += [f'<line x1="{left}" y1="{y:.2f}" x2="{left+pw}" y2="{y:.2f}" stroke="#e1e5eb"/>',
                txt(left-10, f"{y+5:.2f}", f"{value:g}", 13, 'text-anchor="end"')]
    for x in range(1, xmax+1):
        if x == 1 or x == xmax or x % (5 if xmax > 10 else 1) == 0:
            xx = xcoord(x)
            out.append(txt(f"{xx:.2f}", top+ph+23, x, 13, 'text-anchor="middle"'))
    out += [f'<path d="M {left} {top} V {top+ph} H {left+pw}" fill="none" stroke="#475569"/>',
            txt(left+pw/2, height-12, "Epoch (1-based)", 15, 'text-anchor="middle"'),
            f'<text x="19" y="{top+ph/2}" font-size="15" text-anchor="middle" transform="rotate(-90 19 {top+ph/2})">Training loss</text>']
    for i, (label, points, color, dash) in enumerate(series):
        coords = " ".join(f"{xcoord(x):.2f},{ycoord(y):.2f}" for x,y in points)
        out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        out.extend(f'<circle cx="{xcoord(x):.2f}" cy="{ycoord(y):.2f}" r="2.8" fill="{color}"/>' for x,y in points)
        lx, ly = left+15, top+19+i*22
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+28}" y2="{ly-4}" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        out.append(txt(lx+36, ly, label, 13))
    out.append("</g></svg>")
    (OUT / filename).write_text("\n".join(out) + "\n")


def points(path, field="train_loss", zero_based=False):
    return [(r["epoch"] + int(zero_based), r[field]) for r in history(path)]


if __name__ == "__main__":
    old = [
        ("Cleaned, no augmentation", "01_clean_baseline.json", "#0072b2", ""),
        ("Cleaned, D4 augmentation", "02_d4_pretrained.json", "#d55e00", "7 4"),
        ("Original, no augmentation", "03_original_no_aug.json", "#009e73", "2 4"),
    ]
    plot("exploratory_unet_loss.svg", "Exploratory U-Net: cross-entropy training loss",
         "Three 24-epoch runs; one recorded training mean per epoch",
         [(label, points("results/experiment_24epoch/" + path), color, dash)
          for label, path, color, dash in old], .4, .1, 24)
    plot("phase3_unet_ce_loss.svg", "Phase 3 U-Net: cross-entropy training loss",
         "A: 15 epochs; C: 24 epochs",
         [("A", points("results/unet_phase3/exp_A/history.json", zero_based=True), "#0072b2", ""),
          ("C", points("results/unet_phase3/exp_C/history.json", zero_based=True), "#d55e00", "7 4")], .7, .1, 24)
    b = [(int(r["epoch"]), float(r["train_loss"])) for r in rows("possible_b_loss.csv")]
    plot("phase3_unet_d_loss.svg", "U-Net D: training loss",
         "Cross-entropy + Dice; 24 epochs",
         [("U-Net D", points("results/unet_phase3/exp_D/history.json", zero_based=True), "#0072b2", "")], 1.5, .3, 24)
    plot("phase3_unet_ce_dice_loss.svg", "Phase 3 U-Net: cross-entropy + Dice training loss",
         "D: 24 epochs; possible B: only three epochs found",
         [("D", points("results/unet_phase3/exp_D/history.json", zero_based=True), "#0072b2", ""),
          ("Possible B (identity unconfirmed)", b, "#d55e00", "7 4")], 1.5, .3, 24)
    sam = [(int(r["epoch"]), float(r["cumulative_average_loss"])) for r in rows("sam3_lora500_loss.csv")]
    plot("sam3_lora_loss.svg", "SAM3 LoRA: training loss",
         "Last logged cumulative mean each epoch: batches 0–480 of 500; rounded in source log",
         [("SAM3 LoRA (500 training images)", sam, "#0072b2", "")], 500, 100, 10)
