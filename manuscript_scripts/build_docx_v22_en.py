"""Build publication-grade English Word documents (main_v22_en.docx and supplement_v22_en.docx) synchronized with main_v22_en.tex."""
from pathlib import Path
import re
from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

V = Path(__file__).resolve().parents[1]
FIG = V / 'figures'

REF_MAP = {
    'fig:trajectory': '1', 'fig:mechanism': '2', 'fig:spatial': '3', 'fig:boundaries': '4',
    'fig:ed1': '1', 'fig:ed2': '2', 'fig:ed3': '3', 'fig:ed4': '4', 'fig:ed5': '5',
    'fig:ed6': '6', 'fig:ed7': '7', 'fig:ed8': '8', 'fig:ed9': '9', 'fig:ed10': '10',
    'fig:s1': 'S1', 'fig:s2': 'S2', 'fig:s3': 'S3',
    'tab:resource': 'S1', 'tab:overlap': 'S2', 'tab:sens_v40': 'S3', 'tab:factorial': 'S4',
    'tab:validation': 'S5', 'tab:imports_methane': 'S6', 'tab:sites': 'S7', 'tab:scale': 'S8',
    'tab:lca_fu': 'S9', 'tab:heat_boundary': 'S10', 'tab:tea_params': 'S11', 'tab:cost': 'S12',
    'tab:econ_lenses': 'S13', 'tab:rollout_decomp': 'S14', 'tab:literature': 'S15', 'tab:coverage': 'S16',
}

GREEK_AND_SYM = {
    r'\Delta': 'Δ', r'\alpha': 'α', r'\mu': 'μ', r'\eta': 'η', r'\lambda': 'λ', r'\rho': 'ρ',
    r'\phi': 'ϕ', r'\gamma': 'γ', r'\times': '×', r'\to': '→', r'\le': '≤', r'\leq': '≤',
    r'\ge': '≥', r'\geq': '≥', r'\approx': '≈', r'\equiv': '≡', r'\neq': '≠', r'\pm': '±',
    r'\sim': '∼', r'\cdot': '·', r'\in': '∈', r'\subseteq': '⊆',
    r'\cup': '∪', r'\setminus': '∖', r'\sum': '∑', r'\qquad': '    ', r'\quad': '  ',
    r'\,': ' ', r'\ ': ' ', r'\%': '%', r'\{': '{', r'\}': '}',
}


def set_run_fonts(run, font_name='Times New Roman', size_pt=10.5,
                  bold=False, italic=False, color_rgb=(30, 41, 59), sub=False, sup=False):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.subscript = sub
    run.font.superscript = sup
    if color_rgb:
        run.font.color.rgb = RGBColor(*color_rgb)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts')
        rpr.insert(0, rfonts)
    rfonts.set(qn('w:ascii'), font_name)
    rfonts.set(qn('w:hAnsi'), font_name)


def parse_bbl(bbl_path: Path):
    txt = bbl_path.read_text()
    cite_num = {}
    bib_entries = []
    blocks = re.split(r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}', txt)
    idx = 1
    for i in range(1, len(blocks), 2):
        key = blocks[i].strip()
        raw = blocks[i + 1]
        raw = raw.split(r'\end{thebibliography}')[0]
        cite_num[key] = idx
        raw = re.sub(r'\\newblock\s*', ' ', raw)
        raw = re.sub(r'\\penalty\d+\s*', '', raw)
        raw = re.sub(r'\\natexlab\{([^{}]+)\}', r'\1', raw)
        raw = re.sub(r'\\doi\{([^}]+)\}', r'\1', raw)
        raw = re.sub(r'\\url\{([^}]+)\}', r'\1', raw)
        raw = re.sub(r'\\href\{[^}]+\}\{([^}]+)\}', r'\1', raw)
        accents = {'a': 'á', 'e': 'é', 'i': 'í', 'o': 'ó', 'u': 'ú', 'c': 'ć', 'C': 'Ć'}
        umlauts = {'a': 'ä', 'o': 'ö', 'u': 'ü', 'A': 'Ä', 'O': 'Ö', 'U': 'Ü'}
        raw = re.sub(r"\\'\{?([A-Za-z])\}?", lambda m: accents.get(m.group(1), m.group(1)), raw)
        raw = re.sub(r'\\"\{?([A-Za-z])\}?', lambda m: umlauts.get(m.group(1), m.group(1)), raw)
        raw = raw.replace(r'{\ss}', 'ß').replace(r'\ss', 'ß')
        raw = raw.replace(r'\&', '&').replace(r'\_', '_').replace('~', ' ')
        raw = raw.replace('---', '—').replace('--', '–')
        raw = re.sub(r'\{\\em\s+([^{}]+)\}', r'@@IT_S@@\1@@IT_E@@', raw)
        raw = re.sub(r'\\emph\{([^{}]+)\}', r'@@IT_S@@\1@@IT_E@@', raw)
        for _ in range(3):
            raw = re.sub(r'\{([^{}\\]+)\}', r'\1', raw)
        raw = raw.replace('@@IT_S@@', r'\textit{').replace('@@IT_E@@', '}')
        raw = re.sub(r'\s+', ' ', raw).strip()
        bib_entries.append((idx, key, raw))
        idx += 1
    return cite_num, bib_entries


def format_cite_group(keys_str: str, cite_num: dict) -> str:
    nums = sorted(cite_num[k.strip()] for k in keys_str.split(',') if k.strip() in cite_num)
    if not nums:
        return ''
    ranges = []
    s = e = nums[0]
    for n in nums[1:]:
        if n == e + 1:
            e = n
        else:
            ranges.append(f'{s}–{e}' if e - s >= 2 else (f'{s},{e}' if e > s else f'{s}'))
            s = e = n
    ranges.append(f'{s}–{e}' if e - s >= 2 else (f'{s},{e}' if e > s else f'{s}'))
    return '[' + ', '.join(ranges) + ']'


def preprocess_tex_line(text: str, cite_num: dict) -> str:
    text = re.sub(r'\\label\{[^}]+\}', '', text)
    text = re.sub(r'\\Needspace\{[^}]+\}', '', text)
    text = re.sub(r'\\FloatBarrier', '', text)
    text = re.sub(r'\\path\{([^}]+)\}', r'\\texttt{\1}', text)
    text = re.sub(r'\\url\{([^}]+)\}', r'\\texttt{\1}', text)
    text = re.sub(r'\\cite\w*\{([^}]+)\}', lambda m: ' ' + format_cite_group(m.group(1), cite_num), text)
    text = re.sub(r'\\ref\{([^}]+)\}', lambda m: REF_MAP.get(m.group(1), m.group(1)), text)
    text = text.replace(r'\%', '%').replace(r'\&', '&')
    text = text.replace('---', '—').replace('--', '–').replace('~', ' ')
    text = re.sub(r'\s+([,.;:])', r'\1', text)
    text = re.sub(r' {2,}', ' ', text)
    return text


def _find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == '{' and (i == 0 or s[i - 1] != '\\'):
            depth += 1
        elif s[i] == '}' and (i == 0 or s[i - 1] != '\\'):
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def emit_math_tokens(p, math_str: str, size_pt=10.5, bold=False):
    s = math_str.strip()
    while r'\frac{' in s:
        idx_f = s.find(r'\frac{')
        end_n = _find_matching_brace(s, idx_f + 5)
        num = s[idx_f + 6:end_n]
        if end_n + 1 < len(s) and s[end_n + 1] == '{':
            end_d = _find_matching_brace(s, end_n + 1)
            den = s[end_n + 2:end_d]
            s = s[:idx_f] + f'({num})/({den})' + s[end_d + 1:]
        else:
            break
    for cmd_rm in (r'\mathrm{', r'\rm{', r'\text{'):
        while cmd_rm in s:
            idx_r = s.find(cmd_rm)
            open_b = idx_r + len(cmd_rm) - 1
            end_r = _find_matching_brace(s, open_b)
            s = s[:idx_r] + s[open_b + 1:end_r] + s[end_r + 1:]
    s = re.sub(r'\\bar\{([A-Za-z])\}', '\\1\u0304', s)
    s = re.sub(r'\{\\(?:rm|it|bf)\s+([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\(?:rm|it|bf)\b\s*', '', s)
    s = s.replace('CH_4', 'CH₄').replace('CO_2', 'CO₂').replace('H_2', 'H₂')
    s = s.replace(r'\left', '').replace(r'\right', '')
    for k, v in sorted(GREEK_AND_SYM.items(), key=lambda x: -len(x[0])):
        s = s.replace(k, v)
    s = s.replace('-', '−')
    pos = 0
    while pos < len(s):
        m = re.search(r'([_^])(\{([^{}]*)\}|([A-Za-z0-9∗*+−]))', s[pos:])
        if not m:
            chunk = s[pos:].replace('{', '').replace('}', '')
            if chunk:
                r = p.add_run(chunk)
                set_run_fonts(r, size_pt=size_pt, bold=bold, italic=False)
            break
        if m.start() > 0:
            chunk = s[pos:pos + m.start()].replace('{', '').replace('}', '')
            if chunk:
                r = p.add_run(chunk)
                set_run_fonts(r, size_pt=size_pt, bold=bold, italic=False)
        kind = m.group(1)
        val = (m.group(3) if m.group(3) is not None else m.group(4)).replace('{', '').replace('}', '')
        if val:
            r = p.add_run(val)
            set_run_fonts(r, size_pt=size_pt, bold=bold, sub=(kind == '_'), sup=(kind == '^'))
        pos += m.end()


def add_rich_text(p, text: str, cite_num: dict, size_pt=10.5, base_bold=False, base_italic=False, preprocessed=False):
    if not preprocessed:
        text = preprocess_tex_line(text, cite_num)
    n = len(text)
    pos = 0
    buf = []

    def flush_buf():
        if buf:
            plain = ''.join(buf).replace(r'\_', '_').replace('{', '').replace('}', '')
            buf.clear()
            if plain:
                r = p.add_run(plain)
                set_run_fonts(r, size_pt=size_pt, bold=base_bold, italic=base_italic)

    while pos < n:
        if text.startswith(r'\textbf{', pos):
            flush_buf()
            end_b = _find_matching_brace(text, pos + 7)
            add_rich_text(p, text[pos + 8:end_b], cite_num, size_pt=size_pt,
                          base_bold=True, base_italic=base_italic, preprocessed=True)
            pos = end_b + 1
        elif text.startswith(r'\textit{', pos):
            flush_buf()
            end_b = _find_matching_brace(text, pos + 7)
            add_rich_text(p, text[pos + 8:end_b], cite_num, size_pt=size_pt,
                          base_bold=base_bold, base_italic=True, preprocessed=True)
            pos = end_b + 1
        elif text.startswith(r'\texttt{', pos):
            flush_buf()
            end_b = _find_matching_brace(text, pos + 7)
            inner = text[pos + 8:end_b].replace(r'\_', '_')
            r = p.add_run(inner)
            set_run_fonts(r, font_name='Courier New', size_pt=size_pt - 0.5, bold=base_bold)
            pos = end_b + 1
        elif text[pos] == '$':
            flush_buf()
            end_m = text.find('$', pos + 1)
            if end_m == -1:
                buf.append(text[pos])
                pos += 1
            else:
                emit_math_tokens(p, text[pos + 1:end_m], size_pt=size_pt, bold=base_bold)
                pos = end_m + 1
        else:
            buf.append(text[pos])
            pos += 1
    flush_buf()


def parse_figure_macros(fb_path: Path):
    txt = fb_path.read_text()
    figs = {}
    for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{%.*?\\includegraphics\[[^\]]*\]\{([^}]+)\}\s*\\caption\{(.*?)\}\s*\\label\{([^}]+)\}\\end\{figure\}', txt, re.S):
        macro, pdf_name, cap, lab = m.groups()
        num = REF_MAP[lab]
        figs['\\' + macro] = (pdf_name.replace('.pdf', '.png'), f'Fig. {num} | ', cap.strip())
    return figs


def set_booktabs_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>
            <w:insideH w:val="none"/>
            <w:insideV w:val="none"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="1E293B"/></w:tcBorders>'))


def add_tex_table(doc: Document, caption_prefix: str, caption_body: str, tex_table_path: Path, cite_num: dict):
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.space_before = Pt(8)
    cp.paragraph_format.space_after = Pt(3)
    cp.paragraph_format.keep_with_next = True
    r0 = cp.add_run(caption_prefix)
    set_run_fonts(r0, size_pt=9.5, bold=True)
    add_rich_text(cp, caption_body, cite_num, size_pt=9.5)

    lines = [ln.strip() for ln in tex_table_path.read_text().splitlines() if ln.strip()]
    first_ln = lines[0]
    if first_ln.startswith(r'\begin{tabular}{'):
        end_al = _find_matching_brace(first_ln, len(r'\begin{tabular}'))
        align_spec = first_ln[len(r'\begin{tabular}') + 1:end_al]
    else:
        align_spec = ''
    col_aligns = []
    i = 0
    while i < len(align_spec):
        ch = align_spec[i]
        if ch == '>':
            i = _find_matching_brace(align_spec, i + 1) + 1
        elif ch in ('l', 'c', 'r'):
            col_aligns.append(ch)
            i += 1
        elif ch == 'p':
            col_aligns.append('l')
            i = _find_matching_brace(align_spec, i + 1) + 1
        else:
            i += 1

    data_rows = []
    for ln in lines[1:]:
        if ln.startswith((r'\toprule', r'\midrule', r'\bottomrule', r'\end{tabular}')):
            continue
        ln = re.sub(r'\\\\$', '', ln).strip()
        if not ln:
            continue
        cells = [c.strip() for c in re.split(r'(?<!\\)&', ln)]
        data_rows.append(cells)

    tbl = doc.add_table(rows=len(data_rows), cols=len(data_rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row_vals in enumerate(data_rows):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.12
            al = col_aligns[c_idx] if c_idx < len(col_aligns) else 'l'
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if al == 'r' else (WD_ALIGN_PARAGRAPH.CENTER if al == 'c' else WD_ALIGN_PARAGRAPH.LEFT)
            add_rich_text(p, val, cite_num, size_pt=8.8, base_bold=(r_idx == 0))
    set_booktabs_borders(tbl)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure_block(doc: Document, png_name: str, prefix: str, cap_body: str, cite_num: dict, width_mm=176):
    fp = doc.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(6)
    fp.paragraph_format.space_after = Pt(3)
    fp.paragraph_format.keep_with_next = True
    run = fp.add_run()
    run.add_picture(str(FIG / png_name), width=Mm(width_mm))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.space_before = Pt(2)
    cp.paragraph_format.space_after = Pt(8)
    cp.paragraph_format.line_spacing = 1.15
    r0 = cp.add_run(prefix)
    set_run_fonts(r0, size_pt=9.2, bold=True)
    add_rich_text(cp, cap_body, cite_num, size_pt=9.2)


def add_heading_para(doc: Document, title: str, level=1):
    title = title.replace(r'\%', '%').replace(r'\_', '_').replace('---', '—').replace('--', '–')
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(13 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4 if level == 1 else 2.5)
    r = p.add_run(title)
    set_run_fonts(r, font_name='Arial', size_pt=13.5 if level == 1 else 11.0, bold=True)
    return p


def render_tex_section(doc: Document, tex_str: str, cite_num: dict, fig_macros: dict):
    eq_idx = [1]

    def replace_eq(m):
        body = m.group(1).strip()
        numbered = m.group(0).startswith(r'\begin{equation}')
        tag = f'@@EQ_{"N" if numbered else "U"}::{body}@@'
        return '\n\n' + tag + '\n\n'

    tex_str = re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}', replace_eq, tex_str, flags=re.S)
    tex_str = re.sub(r'\\\[(.*?)\\\]', replace_eq, tex_str, flags=re.S)

    blocks = [b.strip() for b in re.split(r'\n\s*\n', tex_str) if b.strip()]
    for blk in blocks:
        while True:
            m_sec = re.match(r'^\\(sub)?section\*\{([^}]+)\}(?:\\label\{[^}]+\})?\s*', blk)
            if not m_sec:
                break
            lvl = 2 if m_sec.group(1) else 1
            add_heading_para(doc, m_sec.group(2).strip(), level=lvl)
            blk = blk[m_sec.end():].strip()
        if not blk:
            continue
        if blk in fig_macros:
            png_n, pref, cap_b = fig_macros[blk]
            add_figure_block(doc, png_n, pref, cap_b, cite_num)
            continue
        if blk.startswith('@@EQ_'):
            kind_eq, body_eq = blk[5:-2].split('::', 1)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            emit_math_tokens(p, body_eq, size_pt=10.5)
            if kind_eq == 'N':
                r = p.add_run(f'    ({eq_idx[0]})')
                set_run_fonts(r, size_pt=10.5)
                eq_idx[0] += 1
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.22
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4.5)
        add_rich_text(p, re.sub(r'\s+', ' ', blk), cite_num, size_pt=10.5)


def render_supplement(doc: Document, supp_tex: str, cite_num: dict):
    ed_part, si_part = supp_tex.split(r'\section*{Supplementary Information}')
    add_heading_para(doc, 'Extended Data Figures', level=1)
    ed_matches = list(re.finditer(
        r'\\includegraphics\[[^\]]*\]\{([^}]+)\}\s*\\caption\{(.*?)\}\s*\\label\{([^}]+)\}\\end\{figure\}',
        ed_part, re.S
    ))
    for idx_m, m in enumerate(ed_matches):
        pdf_n, cap_b, lab = m.groups()
        num = REF_MAP[lab]
        add_figure_block(doc, pdf_n.replace('.pdf', '.png'), f'Extended Data Fig. {num} | ', cap_b.strip(), cite_num, width_mm=176)
        if idx_m < len(ed_matches) - 1:
            doc.add_page_break()

    doc.add_page_break()
    add_heading_para(doc, 'Supplementary Information', level=1)
    si_part = re.sub(r'% SI_HEADER_BEGIN.*?% SI_HEADER_END', '', si_part, flags=re.S)
    si_part = re.sub(r'% SI_SFIG_SETUP_BEGIN.*?% SI_SFIG_SETUP_END', '', si_part, flags=re.S)
    si_part = re.sub(r'^\\label\{[^}]+\}\s*', '', si_part.strip())
    add_author_block(doc, compact=True)
    tokens = []
    sfig_tokens = []

    def tok_table(m):
        cap_t, lab_t, inp_t = m.groups()
        idx_t = len(tokens)
        tokens.append((REF_MAP[lab_t], cap_t.strip(), V / f'{inp_t}.tex'))
        return f'\n\n@@TAB::{idx_t}@@\n\n'

    def tok_sfig(m):
        pdf_n, cap_b, lab_f = m.groups()
        idx_f = len(sfig_tokens)
        sfig_tokens.append((pdf_n.replace('.pdf', '.png'), REF_MAP[lab_f], cap_b.strip()))
        return f'\n\n@@SFIG::{idx_f}@@\n\n'

    si_part = re.sub(
        r'\\begin\{table\}\[[^\]]*\].*?\\caption\{(.*?)\}\s*\\label\{([^}]+)\}\\input\{([^}]+)\}\s*\\end\{table\}',
        tok_table, si_part, flags=re.S
    )
    si_part = re.sub(
        r'\\begin\{figure\}\[[^\]]*\].*?\\includegraphics\[[^\]]*\]\{([^}]+)\}\s*\\caption\{(.*?)\}\s*\\label\{([^}]+)\}\\end\{figure\}',
        tok_sfig, si_part, flags=re.S
    )
    si_part = re.sub(r'\\\[(.*?)\\\]', lambda m: f'\n\n@@EQ_U::{m.group(1).strip()}@@\n\n', si_part, flags=re.S)

    for blk in [b.strip() for b in re.split(r'\n\s*\n', si_part) if b.strip()]:
        while True:
            m_sec = re.match(r'^\\(sub)?section\*\{([^}]+)\}\s*', blk)
            if not m_sec:
                break
            add_heading_para(doc, m_sec.group(2).strip(), level=2 if m_sec.group(1) else 1)
            blk = blk[m_sec.end():].strip()
        if not blk:
            continue
        if blk.startswith('@@TAB::'):
            t_id = int(blk[7:-2])
            s_num, cap_t, t_path = tokens[t_id]
            add_tex_table(doc, f'Supplementary Table {s_num} | ', cap_t, t_path, cite_num)
        elif blk.startswith('@@SFIG::'):
            f_id = int(blk[8:-2])
            png_n, s_fnum, cap_f = sfig_tokens[f_id]
            add_figure_block(doc, png_n, f'Supplementary Fig. {s_fnum} | ', cap_f, cite_num, width_mm=176)
        elif blk.startswith('@@EQ_U::'):
            body_eq = blk[8:-2]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            emit_math_tokens(p, body_eq, size_pt=10.2)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.22
            p.paragraph_format.space_after = Pt(4.5)
            add_rich_text(p, re.sub(r'\s+', ' ', blk), cite_num, size_pt=10.2)


def configure_page(doc: Document):
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(17)
    sec.right_margin = Mm(17)
    sec.top_margin = Mm(18)
    sec.bottom_margin = Mm(18)


def add_author_block(doc: Document, compact=False):
    ap = doc.add_paragraph()
    ap.paragraph_format.space_before = Pt(2)
    ap.paragraph_format.space_after = Pt(3 if compact else 4)
    ap.paragraph_format.line_spacing = 1.15
    authors = [
        ('Xingwen Cao', '1,2', ', '),
        ('Zhengguang Liu', '3', ', '),
        ('Hailong Li', '4', ', '),
        ('Haoran Zhang', '1,2,*', ' & '),
        ('Lingyue Wang', '5', ''),
    ]
    f_sz = 9.8 if compact else 11.0
    fn = 'Times New Roman' if compact else 'Arial'
    for name_s, sup_s, sep_s in authors:
        rn = ap.add_run(name_s)
        set_run_fonts(rn, font_name=fn, size_pt=f_sz, bold=not compact)
        rs = ap.add_run(sup_s)
        set_run_fonts(rs, font_name=fn, size_pt=f_sz, bold=not compact, sup=True)
        if sep_s:
            rsep = ap.add_run(sep_s)
            set_run_fonts(rsep, font_name=fn, size_pt=f_sz, bold=not compact)

    affs = [
        ('1', 'School of Urban Planning and Design, Peking University Shenzhen Graduate School, Shenzhen, Guangdong 518055, China.'),
        ('2', 'Guangdong Provincial Key Laboratory of Energy Transition Risk Perception and Sustainable Governance, Shenzhen, Guangdong 518055, China.'),
        ('3', 'Department of Chemical Engineering, University of Manchester, Manchester M13 9PL, UK.'),
        ('4', 'Future Energy Center, Mälardalen University, 72123 Västerås, Sweden.'),
        ('5', 'School of Information Management, Xinjiang University of Finance and Economics, Urumqi, 830012, China.'),
    ]
    for num_a, txt_a in affs:
        afp = doc.add_paragraph()
        afp.paragraph_format.space_before = Pt(0)
        afp.paragraph_format.space_after = Pt(1.2)
        afp.paragraph_format.line_spacing = 1.12
        r_idx = afp.add_run(num_a)
        set_run_fonts(r_idx, size_pt=8.8 if compact else 9.2, sup=True, color_rgb=(51, 65, 85))
        r_tx = afp.add_run(txt_a)
        set_run_fonts(r_tx, size_pt=8.8 if compact else 9.2, color_rgb=(51, 65, 85))

    cp = doc.add_paragraph()
    cp.paragraph_format.space_before = Pt(1.5)
    cp.paragraph_format.space_after = Pt(6 if compact else 9)
    cp.paragraph_format.line_spacing = 1.12
    rs_star = cp.add_run('*')
    set_run_fonts(rs_star, size_pt=8.8 if compact else 9.2, sup=True, color_rgb=(51, 65, 85))
    corresp_str = (
        'Corresponding author: Haoran Zhang (e-mail: h.zhang@pku.edu.cn).'
        if compact else
        'Corresponding author: Haoran Zhang (e-mail: h.zhang@pku.edu.cn). '
        'Co-author e-mails: xingwen_cao@pku.edu.cn (X.C.); zhengguang.liu@manchester.ac.uk (Z.L.); hailong.li@mdu.se (H.L.); wlingyue@xjufe.edu.cn (L.W.).'
    )
    rc_tx = cp.add_run(corresp_str)
    set_run_fonts(rc_tx, size_pt=8.8 if compact else 9.2, color_rgb=(51, 65, 85))


def build_all_docx():
    cite_num, bib_entries = parse_bbl(V / 'main_v22_en.bbl')
    fig_macros = parse_figure_macros(V / 'sections/figure_blocks.tex')
    main_tex = (V / 'main_v22_en.tex').read_text()
    m_en = re.search(r'\\LARGE\\bfseries\s*(.*?)\\par\}', main_tex)
    title_en = m_en.group(1).strip()

    # 1. Full combined manuscript main_v22_en.docx
    doc = Document()
    configure_page(doc)

    tp_en = doc.add_paragraph()
    tp_en.paragraph_format.space_before = Pt(2)
    tp_en.paragraph_format.space_after = Pt(5)
    tp_en.paragraph_format.line_spacing = 1.15
    tr_en = tp_en.add_run(title_en)
    set_run_fonts(tr_en, font_name='Arial', size_pt=16.5, bold=True)

    add_author_block(doc, compact=False)

    # Bold Nature-style unheaded summary paragraph (Abstract)
    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ap.paragraph_format.line_spacing = 1.20
    ap.paragraph_format.space_before = Pt(0)
    ap.paragraph_format.space_after = Pt(8)
    add_rich_text(ap, re.sub(r'\s+', ' ', (V / 'sections/abstract.tex').read_text().strip()), cite_num, size_pt=10.5, base_bold=True)

    for sec_file in ['introduction.tex', 'results.tex', 'discussion.tex', 'methods.tex']:
        render_tex_section(doc, (V / 'sections' / sec_file).read_text(), cite_num, fig_macros)

    add_heading_para(doc, 'References', level=1)
    for idx, _, raw_bib in bib_entries:
        bp = doc.add_paragraph()
        bp.paragraph_format.line_spacing = 1.14
        bp.paragraph_format.space_before = Pt(0)
        bp.paragraph_format.space_after = Pt(2.5)
        bp.paragraph_format.left_indent = Mm(7.5)
        bp.paragraph_format.first_line_indent = Mm(-7.5)
        r_num = bp.add_run(f'{idx}. ')
        set_run_fonts(r_num, size_pt=9.2)
        add_rich_text(bp, raw_bib, cite_num, size_pt=9.2)

    doc.add_page_break()
    supp_tex = (V / 'sections/supplement.tex').read_text()
    render_supplement(doc, supp_tex, cite_num)
    doc.save(V / 'main_v22_en.docx')

    # 2. Standalone supplement_v22_en.docx
    sdoc = Document()
    configure_page(sdoc)
    stp = sdoc.add_paragraph()
    stp.paragraph_format.space_after = Pt(8)
    sr = stp.add_run(title_en + ' — Extended Data & Supplementary Information')
    set_run_fonts(sr, font_name='Arial', size_pt=13.5, bold=True)
    render_supplement(sdoc, supp_tex, cite_num)
    sdoc.save(V / 'supplement_v22_en.docx')
    print(f'Built main_v22_en.docx and supplement_v22_en.docx (references={len(bib_entries)})')


if __name__ == '__main__':
    build_all_docx()
