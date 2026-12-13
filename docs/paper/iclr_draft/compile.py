"""Compile the editable article without regenerating figures or changing text."""
import argparse,json,os,subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tex-bin',type=Path)
    p.add_argument('--entry',default='draft',choices=['draft','supplement'])
    a=p.parse_args();root=Path(__file__).resolve().parent;build=root/'build';build.mkdir(exist_ok=True)
    env=os.environ.copy()
    if a.tex_bin:env['PATH']=str(a.tex_bin)+os.pathsep+env['PATH']
    commands=[['pdflatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory=build',a.entry+'.tex'],['bibtex','build/'+a.entry]]
    run=[]
    for i,cmd in enumerate([commands[0],commands[1],commands[0],commands[0],commands[0]]):
        result=subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        (build/f'{a.entry}-pass-{i}.txt').write_text(result.stdout,encoding='utf-8')
        run.append({'command':cmd,'exit_code':result.returncode})
        if result.returncode:raise RuntimeError(result.stdout[-7000:])
    log=(build/(a.entry+'.log')).read_text(errors='replace')
    failures=[s for s in ['There were undefined references','There were undefined citations','Missing character:','LaTeX Error:','Citation `'] if s in log]
    if failures:raise RuntimeError(str(failures))
    (root/(a.entry+'.pdf')).write_bytes((build/(a.entry+'.pdf')).read_bytes())
    (build/(a.entry+'-commands.json')).write_text(json.dumps(run,indent=2))
    print(root/(a.entry+'.pdf'))

if __name__=='__main__':main()
