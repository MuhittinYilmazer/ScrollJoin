"""Regenerate the aggregate count chart from published measurements."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
batches = [json.loads((root / 'results' / name).read_text()) for name in ['summary.json', 'followup.json']]
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 456" role="img">',
     '<title>Both outer planes support 108 of 151 ScrollJoin pairs and 65 of 151 geometry picks</title>',
     '<rect width="900" height="456" rx="14" fill="#102629"/>',
     '<g fill="#f6f5ed" font-family="system-ui, sans-serif">']


def label(x, y, text, size=14, color='#f6f5ed', bold=False):
    weight = 650 if bold else 400
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')


label(30, 40, 'How often did both outer sections support a proposal?', 24, bold=True)
label(30, 68, 'Same number of suggestions per center plane   /   24 centers   /   8 scrolls', 15, '#b9d0cb')
label(30, 110, 'SCROLL', 12, '#b9d0cb', True)
label(195, 110, 'GEOMETRY', 12, '#ffbf7e', True)
label(335, 110, 'SCROLLJOIN', 12, '#81e2ca', True)
label(500, 110, 'SHARE WITH TWO OUTER MATCHES', 12, '#b9d0cb', True)
for i, (volume, metrics) in enumerate(row for b in batches for row in b['per_scroll'].items()):
    y = 140+i*34+(8 if i >= 4 else 0)
    label(30, y, volume, 15)
    for j, (key, color) in enumerate([('geometry', '#ffbf7e'), ('both', '#81e2ca')]):
        a = metrics['natural'][key]
        count, n = a['outer_both'], a['n']
        label(195+j*140, y, f'{count} / {n}', 15, color, True)
        top = y-13+9*j
        s.append(f'<rect x="500" y="{top}" width="360" height="6" rx="3" fill="#284347"/>')
        s.append(f'<rect x="500" y="{top}" width="{360*count/n:.2f}" height="6" rx="3" fill="{color}"/>')
s.append('<path d="M30 261H865" stroke="#46625d"/>')
label(30, 431, 'Outer sections share the same prediction source. Physical identity still needs confirmation.', 14, '#b9d0cb')
s.append('</g></svg>')
(root/'docs'/'support.svg').write_text('\n'.join(s)+'\n')
