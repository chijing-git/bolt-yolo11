"""Markdown to DOCX converter for system_architecture_analysis.md"""
import re
import os
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

INPUT = r"docs\system_architecture_analysis.md"
OUTPUT = r"docs\system_architecture_analysis.docx"

doc = Document()

# ── Styles ──────────────────────────────────────────────────
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)

for level in range(1, 4):
    h = doc.styles[f'Heading {level}']
    h.font.name = 'Times New Roman'
    h.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    h.font.color.rgb = RGBColor(0, 0, 0)
    if level == 1:
        h.font.size = Pt(18)
    elif level == 2:
        h.font.size = Pt(15)
    else:
        h.font.size = Pt(13)

# ── Helper functions ────────────────────────────────────────
def add_code_block(text, language=""):
    """Add a formatted code block paragraph."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(1)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    # Light grey shading
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), 'F0F0F0')
    shd.set(qn('w:val'), 'clear')
    run.element.rPr.append(shd)
    return p

def add_inline_paragraph(text, bold=False, italic=False, color=None, size=None, alignment=None):
    """Add a runtime-formatted paragraph."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    if size:
        run.font.size = Pt(size)
    if alignment is not None:
        p.alignment = alignment
    return p

def add_table_from_md(header_line, sep_line, data_lines):
    """Parse a simple markdown table and add to doc."""
    def split_row(row):
        return [c.strip() for c in row.strip('|').split('|')]

    headers = split_row(header_line)
    rows = [split_row(l) for l in data_lines if l.strip().startswith('|')]

    num_cols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=num_cols)
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(10)
        run.font.name = 'Times New Roman'
        run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    # Data rows
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ''
            run = cell.paragraphs[0].add_run(val)
            run.font.size = Pt(10)
            run.font.name = 'Times New Roman'
            run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    doc.add_paragraph()  # spacer after table

def process_latex_to_plain(text):
    """Convert LaTeX math mode to readable plain text."""
    # Remove $$ delimiters and simplify
    text = re.sub(r'\$\$', '', text)
    text = re.sub(r'\$\b', '', text)
    text = re.sub(r'\b\$', '', text)
    # Greek letters
    greek = {
        '\\mathbf': '', '\\text': '', '\\hat': '', '\\bar': '', '\\mathcal': '',
        '\\rightarrow': '→', '\\xrightarrow': '→', '\\cdot': '·', '\\times': '×',
        '\\Longrightarrow': '⟹', '\\forall': '∀', '\\in': '∈', '\\mathbb': '',
        '\\sum': 'Σ', '\\prod': 'Π', '\\int': '∫', '\\infty': '∞',
        '\\partial': '∂', '\\Delta': 'Δ', '\\nabla': '∇', '\\lambda': 'λ',
        '\\sigma': 'σ', '\\Sigma': 'Σ', '\\alpha': 'α', '\\beta': 'β',
        '\\theta': 'θ', '\\Theta': 'Θ', '\\mu': 'μ', '\\pi': 'π',
        '\\phi': 'φ', '\\Phi': 'Φ', '\\omega': 'ω', '\\Omega': 'Ω',
        '\\gamma': 'γ', '\\Gamma': 'Γ', '\\epsilon': 'ε', '\\varepsilon': 'ε',
        '\\delta': 'δ', '\\Delta': 'Δ', '\\eta': 'η', '\\rho': 'ρ',
        '\\xi': 'ξ', '\\Xi': 'Ξ', '\\zeta': 'ζ', '\\tau': 'τ',
        '\\approx': '≈', '\\geq': '≥', '\\leq': '≤', '\\neq': '≠',
        '\\equiv': '≡', '\\pm': '±', '\\mp': '∓',
        '\\subset': '⊂', '\\supset': '⊃', '\\subseteq': '⊆',
        '\\perp': '⊥', '\\parallel': '∥', '\\angle': '∠',
        '\\langle': '⟨', '\\rangle': '⟩', '\\lfloor': '⌊', '\\rfloor': '⌋',
        '\\cdots': '···', '\\ldots': '…', '\\vdots': '⋮', '\\ddots': '⋱',
        '\\|': '‖', '\\vert': '|',
        '\\top': 'ᵀ', '\\text{end}': 'end', '\\text{cam}': 'cam',
        '\\text{base}': 'base',
    }
    for latex, plain in greek.items():
        text = text.replace(latex, plain)
    # Remove braces
    text = re.sub(r'[{}]', '', text)
    # Collapse multiple spaces
    text = re.sub(r' +', ' ', text)
    return text

# ── Read markdown ───────────────────────────────────────────
with open(INPUT, 'r', encoding='utf-8') as f:
    lines = f.readlines()

i = 0
in_code_block = False
code_lines = []
in_table = False
table_header = ""
table_sep = ""
table_data = []
in_latex = False
latex_lines = []

while i < len(lines):
    line = lines[i].rstrip('\n')

    # ── Code blocks ───────────────────────────────────────
    if line.startswith('```'):
        if in_code_block:
            add_code_block('\n'.join(code_lines))
            code_lines = []
            in_code_block = False
        else:
            in_code_block = True
        i += 1
        continue

    if in_code_block:
        code_lines.append(line)
        i += 1
        continue

    # ── LaTeX block ($$ ... $$) ─────────────────────────────
    latex_match = re.match(r'^\$\$(.*)', line)
    if latex_match:
        content = latex_match.group(1).strip()
        if content.endswith('$$'):
            # single-line
            content = content[:-2].strip()
            if '\\tag' in content:
                # Complex equation - keep as plain text
                pass
            p = doc.add_paragraph(process_latex_to_plain(content))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(11)
        else:
            # multi-line latex block start
            latex_lines = [content] if content else []
            in_latex = True
        i += 1
        continue

    if in_latex:
        if line.startswith('$$') or line.strip() == '$$':
            in_latex = False
            full = ' '.join(latex_lines)
            p = doc.add_paragraph(process_latex_to_plain(full))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if p.runs:
                p.runs[0].italic = True
                p.runs[0].font.size = Pt(11)
        else:
            latex_lines.append(line)
        i += 1
        continue

    # ── Table detection ────────────────────────────────────
    if re.match(r'^\|.+\|$', line) and '---' in line:
        # This is the separator line for a table
        if table_header:
            table_sep = line
        i += 1
        continue

    if re.match(r'^\|.+\|$', line):
        if table_header:
            # Already have header, this is a data row
            table_data.append(line)
        else:
            # Start new table
            if i + 1 < len(lines) and '---' in lines[i + 1]:
                table_header = line
            else:
                # It's a single row, but still a table-like structure
                # Just handle as inline code
                p = doc.add_paragraph(line)
                for run in p.runs:
                    run.font.name = 'Consolas'
                    run.font.size = Pt(9)
        i += 1
        continue

    # ── Flush pending table ─────────────────────────────────
    if table_header and not re.match(r'^\|.+\|$', line):
        add_table_from_md(table_header, table_sep, table_data)
        table_header = ""
        table_sep = ""
        table_data = []

    # ── Headings ────────────────────────────────────────────
    if line.startswith('### '):
        doc.add_heading(line[4:].strip(), level=3)
    elif line.startswith('## '):
        doc.add_heading(line[3:].strip(), level=2)
    elif line.startswith('# '):
        doc.add_heading(line[2:].strip(), level=1)
    elif line.strip() == '---':
        doc.add_paragraph('─' * 60)
    elif line.strip() == '':
        if i > 0 and lines[i - 1].strip() != '':
            pass  # paragraph spacing handled by style
    elif line.strip().startswith('- '):
        # List item
        text = line.strip()[2:]
        p = doc.add_paragraph(text, style='List Bullet')
    elif re.match(r'^\d+\.\s', line.strip()):
        text = re.sub(r'^\d+\.\s', '', line.strip())
        p = doc.add_paragraph(text, style='List Number')
    elif re.match(r'^\*\*.*\*\*$', line):
        # Bold-only line
        text = line.strip().strip('*')
        add_inline_paragraph(text, bold=True, size=13)
    elif re.search(r'\*\*.*\*\*', line) or re.search(r'`[^`]+`', line):
        # Mixed formatting line - handle inline formatting
        p = doc.add_paragraph()
        # Simple tokenizer for bold and code
        tokens = re.split(r'(\*\*.*?\*\*|`[^`]+`|\$[^$]+\$)', line)
        for token in tokens:
            if token.startswith('**') and token.endswith('**'):
                run = p.add_run(token[2:-2])
                run.bold = True
            elif token.startswith('`') and token.endswith('`'):
                run = p.add_run(token[1:-1])
                run.font.name = 'Consolas'
                run.font.size = Pt(10)
            elif token.startswith('$') and token.endswith('$'):
                run = p.add_run(process_latex_to_plain(token))
                run.italic = True
                run.font.size = Pt(11)
            else:
                run = p.add_run(token)
    else:
        # Normal paragraph
        # Check if it's a LaTeX inline line
        if '$$' in line:
            line = process_latex_to_plain(line)
        doc.add_paragraph(line.strip())

    i += 1

# Flush any remaining table
if table_header:
    add_table_from_md(table_header, table_sep, table_data)

# ── Page setup ──────────────────────────────────────────────
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)

doc.save(OUTPUT)
print(f"✅ DOCX saved to: {OUTPUT}")