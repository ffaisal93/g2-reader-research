"""Package only portable LaTeX sources, excluding local identifying manifests."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parents[1]
files=[root/n for n in ['main.tex','acl.sty','acl_natbib.bst','references.bib']]
for folder in ['tables','figures']:
 files+=list((root/folder).glob('*.tex'))
files += list((root/'figures').glob('*.pdf'))
files += [root/'compact_methods_preview.tex']
files += [root/'scripts/draw_method_diagrams.py', root/'scripts/draw_compact_method_diagrams.py', root/'scripts/draw_experiment_diagrams.py', root/'figures/METHOD_DIAGRAMS.md']
files += list((root/'figures').glob('*_overview.svg'))
files += list((root/'figures').glob('*_column.svg'))
files += [root/'figures/methods_side_by_side.svg']
files += [root/'figures'/(name+'.svg') for name in ['e2_draft_refine','e3_check_refine','e4_answer_route']]
files += [root/'data/prompts_tex.tex']
files += [root/'data'/n for n in ['current_comparison.csv','study_evidence.json','results.csv']]
with ZipFile(root/'draft_refine_acl_overleaf.zip','w',ZIP_DEFLATED) as z:
 for p in files:z.write(p,p.relative_to(root))
 z.writestr('README_BUILD.txt','Set main.tex as the main document. Compile with pdfLaTeX and BibTeX. ACL anonymous review mode is enabled. This is an exploratory working draft, not a submission-ready manuscript. Data provenance, author identities and local manifests are intentionally excluded from this portable source package.\n')
print('Packaged',len(files),'portable source files.')
