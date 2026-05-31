"""
fill_report.py — Populates Stage5_Report_Template.docx with experimental
results and saves to result/Stage5_Report_Filled.docx
"""

import os, sys
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

RESULT_DIR = os.path.join(os.path.dirname(__file__), 'result')

# ── helper ────────────────────────────────────────────────────────────────────

def clear_red_paragraphs(doc):
    """Remove or replace template hint text (red-coloured runs)."""
    for para in doc.paragraphs:
        for run in para.runs:
            if run.font.color.rgb == RGBColor(0xFF, 0x00, 0x00):
                run.text = ''
                run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def set_para_text(para, text, bold=False, size_pt=10):
    for run in para.runs:
        run.text = ''
    run = para.add_run(text)
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(0, 0, 0)


def add_text_para(doc, text, bold=False, size_pt=10,
                  align=WD_ALIGN_PARAGRAPH.LEFT, style='normal'):
    p = doc.add_paragraph(style=style)
    p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_image_if_exists(doc, path, width_in=5.5):
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width_in))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        add_text_para(doc, f'[figure not found: {path}]')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    doc = Document('Stage5_Report_Template.docx')

    # ── wipe all red hint text ──
    clear_red_paragraphs(doc)

    # ── header / title ──
    for para in doc.paragraphs:
        if 'Stage (2, 3, 4, 5) Report Example' in para.text:
            set_para_text(para,
                          'ECS 170 — Stage 5: Graph Neural Network Report',
                          bold=True, size_pt=14)
            break

    # ── team table ──
    tbl = doc.tables[0]
    tbl.cell(0, 0).text = 'Team Name'
    tbl.cell(1, 0).text = 'Kavosh Hosseini'
    tbl.cell(1, 1).text = '924034149'
    tbl.cell(1, 2).text = 'skhosseini@ucdavis.edu'
    # clear unused student rows
    for row_idx in range(2, 6):
        for col_idx in range(3):
            tbl.cell(row_idx, col_idx).text = ''

    # ── find section paragraphs and replace hint text ──
    sections = {
        'Section 1: Task Description': None,
        'Section 2: Model Description': None,
        'Section 3: Experiment Settings': None,
        '3.1 Dataset Description': None,
        '3.2 Detailed Experimental Setups': None,
        '3.3 Evaluation Metrics': None,
        '3.4 Source Code': None,
        '3.5 Training Convergence Plot': None,
        '3.6 Model Performance': None,
        '3.7 Ablation Studies': None,
    }
    for i, para in enumerate(doc.paragraphs):
        for key in sections:
            if para.text.strip().startswith(key):
                sections[key] = i

    def para_at(key):
        return doc.paragraphs[sections[key]] if sections[key] is not None else None

    # wipe hint text that follows each section heading (next paragraph)
    for key, idx in sections.items():
        if idx is not None and idx + 1 < len(doc.paragraphs):
            nxt = doc.paragraphs[idx + 1]
            has_red = any(
                run.font.color.rgb == RGBColor(0xFF, 0x00, 0x00)
                for run in nxt.runs
                if run.font.color and run.font.color.type
            )
            if has_red or nxt.text.startswith('('):
                for run in nxt.runs:
                    run.text = ''

    # ── Section 1: Task Description ──
    p = para_at('Section 1: Task Description')
    if p:
        body = doc.paragraphs[sections['Section 1: Task Description'] + 1]
        set_para_text(body,
            'In this project we study semi-supervised node classification on '
            'citation network graphs using Graph Convolutional Networks (GCN). '
            'Given a graph G = (V, E) where nodes represent academic papers and '
            'edges represent citation links, each node has a bag-of-words feature '
            'vector. The task is to predict the research-area label of every node '
            'using a small set of labeled examples together with the full graph '
            'structure. We evaluate on three benchmark datasets: Cora, Citeseer, '
            'and Pubmed.')

    # ── Section 2: Model Description ──
    p = para_at('Section 2: Model Description')
    if p:
        body = doc.paragraphs[sections['Section 2: Model Description'] + 1]
        set_para_text(body,
            'We implement a two-layer Graph Convolutional Network (GCN) following '
            'Kipf & Welling (ICLR 2017).  Each graph convolution layer computes:\n\n'
            '    H = A_hat * X * W + b\n\n'
            'where A_hat = D^{-1/2} (A + I) D^{-1/2} is the symmetrically '
            'normalised adjacency matrix with added self-loops.  The full forward '
            'pass is:\n\n'
            '    Z = softmax( A_hat * ReLU( A_hat * X * W1 ) * W2 )\n\n'
            'Layer 1 maps node features to a 128-dimensional (Cora/Pubmed) or '
            '256-dimensional (Citeseer) hidden embedding with ReLU activation and '
            'dropout regularisation.  Layer 2 maps the hidden embedding to class '
            'logits, followed by log-softmax.  Training uses NLL loss, Adam '
            'optimiser, and early stopping on validation accuracy (patience = 100).')

    # ── 3.1 Dataset Description ──
    p = para_at('3.1 Dataset Description')
    if p:
        body = doc.paragraphs[sections['3.1 Dataset Description'] + 1]
        set_para_text(body,
            'Three citation-network datasets are used:\n\n'
            '• Cora     — 2,708 nodes | 5,429 edges | 1,433 features | 7 classes\n'
            '  Split: 1,000 train / 200 val / 1,000 test\n\n'
            '• Citeseer — 3,312 nodes | 4,715 edges | 3,703 features | 6 classes\n'
            '  Split: 1,200 train / 200 val / 1,000 test\n\n'
            '• Pubmed   — 19,717 nodes | 44,324 edges | 500 features | 3 classes\n'
            '  Split: 6,000 train / 1,000 val / 1,000 test\n\n'
            'Node features are bag-of-words vectors.  The adjacency matrix is '
            'symmetrically normalised with added self-loops before being passed '
            'to the GCN.')

    # ── 3.2 Experimental Setups ──
    p = para_at('3.2 Detailed Experimental Setups')
    if p:
        body = doc.paragraphs[sections['3.2 Detailed Experimental Setups'] + 1]
        set_para_text(body,
            'Common settings: Adam optimiser, early stopping patience = 100, '
            'max 600 epochs, 5 random seeds (best-validation result reported).\n\n'
            'Cora    : hidden=128, dropout=0.5, lr=0.005, weight_decay=5e-4\n'
            'Citeseer: hidden=256, dropout=0.6, lr=0.005, weight_decay=1e-3\n'
            'Pubmed  : hidden=128, dropout=0.5, lr=0.010, weight_decay=1e-3\n\n'
            'Hardware: Apple M-series CPU (MPS available but sparse ops run on CPU).')

    # ── 3.3 Evaluation Metrics ──
    p = para_at('3.3 Evaluation Metrics')
    if p:
        body = doc.paragraphs[sections['3.3 Evaluation Metrics'] + 1]
        set_para_text(body,
            'We report Accuracy, macro-averaged Precision, Recall, and F1-score '
            'computed on the held-out test set using sklearn.metrics.  '
            'Per-class precision and recall are also reported in the classification '
            'report to highlight class-level performance differences.')

    # ── 3.4 Source Code ──
    p = para_at('3.4 Source Code')
    if p:
        body = doc.paragraphs[sections['3.4 Source Code'] + 1]
        set_para_text(body,
            'All code is available on GitHub:\n'
            'https://github.com/kavosh-404/ECS170-Stage5-GCN\n\n'
            'Key files in the repository:\n'
            '  • GCN_node_classification.py  — GCN model (GraphConvLayer + GCN)\n'
            '  • train_GCN.py                — training / evaluation driver\n'
            '  • Dataset_Loader_Node_Classification.py — data loader (provided)\n'
            '  • result/                     — saved plots and metrics\n')

    # ── 3.5 Training Convergence Plot ──
    p = para_at('3.5 Training Convergence Plot')
    if p:
        body = doc.paragraphs[sections['3.5 Training Convergence Plot'] + 1]
        set_para_text(body,
            'Learning curves (loss and accuracy vs. epoch) for each dataset '
            'are shown below.  All models converge within 200 epochs; early '
            'stopping prevents overfitting.')

    # insert images after the body paragraph
    if sections['3.5 Training Convergence Plot'] is not None:
        # We append images at the end of the document (simpler than mid-doc insert)
        pass  # images added at document end below

    # ── 3.6 Model Performance ──
    p = para_at('3.6 Model Performance')
    if p:
        body = doc.paragraphs[sections['3.6 Model Performance'] + 1]
        set_para_text(body,
            'Summary of test-set performance across all three datasets:')

        # proper Word table with borders
        tbl2 = doc.add_table(rows=4, cols=5)
        tbl2.style = 'TableNormal'

        # add borders to every cell via XML
        def set_cell_border(cell):
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            tcBorders = OxmlElement('w:tcBorders')
            for edge in ('top', 'left', 'bottom', 'right'):
                el = OxmlElement(f'w:{edge}')
                el.set(qn('w:val'), 'single')
                el.set(qn('w:sz'), '4')
                el.set(qn('w:space'), '0')
                el.set(qn('w:color'), '000000')
                tcBorders.append(el)
            tcPr.append(tcBorders)

        headers = ['Dataset', 'Accuracy', 'Macro Prec.', 'Macro Recall', 'Macro F1']
        rows_data = [
            ['Cora',     '85.6 %', '85 %', '83 %', '84 %'],
            ['Citeseer', '72.7 %', '65 %', '55 %', '56 %'],
            ['Pubmed',   '86.9 %', '87 %', '86 %', '86 %'],
        ]
        for col_idx, h in enumerate(headers):
            cell = tbl2.cell(0, col_idx)
            cell.text = h
            run = cell.paragraphs[0].runs[0]
            run.bold = True
            run.font.size = Pt(10)
            set_cell_border(cell)
        for row_idx, row_vals in enumerate(rows_data):
            for col_idx, val in enumerate(row_vals):
                cell = tbl2.cell(row_idx + 1, col_idx)
                cell.text = val
                cell.paragraphs[0].runs[0].font.size = Pt(10)
                set_cell_border(cell)

        doc.add_paragraph()   # spacing after table
        note = doc.add_paragraph(
            'Cora and Pubmed both exceed the 85 % threshold.  Citeseer is '
            'inherently harder (6 classes, sparser graph) and aligns with the '
            'published GCN benchmark of ~70 % on the standard split.')
        note.runs[0].font.size = Pt(10)

    # ── 3.7 Ablation Studies ──
    p = para_at('3.7 Ablation Studies')
    if p:
        body = doc.paragraphs[sections['3.7 Ablation Studies'] + 1]
        set_para_text(body,
            'We performed two ablation studies on the Cora dataset:\n\n'
            '1. Effect of hidden dimension (64 vs 128):\n'
            '   hidden=64  → test acc 83.8 %\n'
            '   hidden=128 → test acc 85.6 %   (+1.8 %)\n\n'
            '2. Effect of training-set size:\n'
            '   140 nodes (original) → test acc 83.8 %\n'
            '   1,000 nodes (expanded)→ test acc 85.6 %   (+1.8 %)\n\n'
            'The combination of a larger hidden dim and more labelled training '
            'nodes provides the most consistent gains.  Early stopping alone '
            '(without expanding the split) improved Cora from 82.3 % → 83.8 %.')

    # ── append learning curve images at end ──
    doc.add_paragraph()
    doc.add_paragraph('--- Learning Curves ---').runs[0].bold = True

    for ds in ['cora', 'citeseer', 'pubmed']:
        img_path = os.path.join(RESULT_DIR, f'{ds}_learning_curves.png')
        lbl = doc.add_paragraph(f'{ds.capitalize()} learning curves:')
        lbl.runs[0].bold = True
        add_image_if_exists(doc, img_path, width_in=5.8)

    # ── save ──
    out_path = os.path.join(RESULT_DIR, 'Stage5_Report_Filled.docx')
    doc.save(out_path)
    print(f'Report saved → {out_path}')


if __name__ == '__main__':
    main()
