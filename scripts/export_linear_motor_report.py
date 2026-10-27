"""Export a notebook report with local equation images and offline canvas players."""
from pathlib import Path
from base64 import b64encode
from html import escape
from io import BytesIO
import re

import nbformat
from nbconvert import HTMLExporter
from matplotlib.mathtext import math_to_image

ROOT = Path(__file__).resolve().parents[1]


def export_report(notebook_path=None):
    path = Path(notebook_path) if notebook_path else ROOT/'linearMotor.ipynb'
    nb = nbformat.read(path,as_version=4)
    nb.metadata.pop('widgets',None)
    nb.metadata['title']='Linear motor vibration table | Engineering investigation'
    equation_count=0

    def equation(match):
        nonlocal equation_count
        equation_count+=1
        latex=(match.group(1) if match.group(1) is not None else match.group(2)).strip().replace('\n',' ')
        latex=latex.replace(r'\mathbf1',r'\mathbf{1}').replace(r'\le ',r'\leq ')
        latex=re.sub(r'\\sqrt(\d)',r'\\sqrt{\1}',latex)
        buffer=BytesIO()
        math_to_image('$'+latex+'$',buffer,format='svg',dpi=150,color='#102740')
        data=b64encode(buffer.getvalue()).decode('ascii')
        block=match.group(1) is not None
        img='<img alt="'+escape(latex,quote=True)+'" src="data:image/svg+xml;base64,'+data+'" style="max-width:100%;vertical-align:middle;'+('' if block else 'max-height:2.5em;')+'"/>'
        return '\n<div style="overflow-x:auto;padding:10px 0;text-align:center">'+img+'</div>\n' if block else img

    for cell in nb.cells:
        if cell.cell_type=='markdown':
            cell.source=re.sub(r'\$\$(.*?)\$\$|\$([^$\n]+)\$',equation,cell.source,flags=re.S)
        elif cell.cell_type=='code':
            for output in cell.get('outputs',[]):
                if 'application/vnd.jupyter.widget-view+json' in output.get('data',{}):
                    output.data={'text/html':'<p><em>The live parameter explorer is available in the editable notebook. Saved results and the three animation players work offline here.</em></p>'}
    exporter=HTMLExporter()
    exporter.exclude_input=True
    exporter.exclude_input_prompt=True
    exporter.exclude_output_prompt=True
    body,_=exporter.from_notebook_node(nb)
    # Outer template JS handles CDN math/widgets/Mermaid; all are unnecessary here.
    # iframe srcdoc scripts are HTML-escaped and are deliberately preserved.
    body=re.sub(r'<script\b[^>]*>.*?</script\s*>','',body,flags=re.S|re.I)
    output=ROOT/'outputs'/'linear_motor'/'linear_motor_report.html'
    output.write_text(body,encoding='utf-8')
    print(f'Exported offline report: {equation_count} equation images, 3 embedded players.',flush=True)
    return output


if __name__=='__main__':
    export_report()
