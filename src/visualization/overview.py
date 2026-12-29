"""Editable overview of the protocol. No participant data or manuscript artwork."""
from pathlib import Path
from html import escape
import sys

TITLE = 'Virtual disembodiment · Figure 1'
STEPS = ['EEG histories|Body input conditions', 'Model states|Readout and forecast', 'History attenuation|Fixed and refitted readers', 'State intervention|Targeted and random']


def draw():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="205" viewBox="0 0 980 205">',
             '<rect width="980" height="205" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#143348">',
             f'<text x="22" y="35" font-size="22" font-weight="bold">{escape(TITLE)}</text>']
    for i, label in enumerate(STEPS):
        left = 20 + i * 237
        name, detail = map(escape, label.split('|'))
        parts.extend([f'<rect x="{left}" y="58" width="225" height="97" rx="6" fill="#ecf4f5"/>',
                      f'<text x="{left+13}" y="84" fill="#007a79" font-size="14">0{i+1}</text>',
                      f'<text x="{left+13}" y="110" font-size="16" font-weight="bold">{name}</text>',
                      f'<text x="{left+13}" y="135" font-size="15">{detail}</text>'])
    parts.append('<text x="22" y="185" font-size="14">Independent guide to the study design. See the panel index for available inputs.</text></g></svg>')
    return '\n'.join(parts) + '\n'


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x', encoding='utf8', newline='') as output:
        output.write(draw())
