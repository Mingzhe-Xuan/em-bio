# Editable paper sections

These are the actual inputs read by `../main.tex`. Edit them directly, then run
`python ../compile.py` from this directory or `python compile.py` from its parent.
The compile script resolves the paper directory from its own location.

The numbered files form the main text. `statements.tex` precedes the bibliography;
`appendix.tex` follows it. All cross-references use LaTeX labels. No generation
step replaces these files during compilation.
