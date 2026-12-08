"""Version-matched human GO BP memberships with conservative ancestor propagation."""
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import re
import shutil
from emfm.data.download import sha256_file


def parse_go_basic(lines):
    terms={};current=None;version=None
    def finish():
        if current is None:return
        if not {'id','name','namespace'}<=current.keys() or not re.fullmatch(r'GO:\d{7}',current['id']):
            raise ValueError('Complete uniquely identified GO terms required')
        if current['id'] in terms:raise ValueError('Duplicate ontology term')
        terms[current['id']]=current.copy()
    for raw in lines:
        line=raw.strip()
        if line.startswith('data-version:'):
            match=re.fullmatch(r'data-version: releases/(\d{4}-\d{2}-\d{2})',line)
            if not match or version is not None:raise ValueError('One explicit dated ontology version required')
            version=match[1]
        if line.startswith('['):
            finish();current={'parents':[],'alt_ids':[],'obsolete':False} if line=='[Term]' else None
        elif current is not None:
            key,separator,value=line.partition(': ')
            if not separator:continue
            if key in ('id','name','namespace'):
                if key in current:raise ValueError('Duplicate scalar ontology field')
                current[key]=value
            elif key=='alt_id':current['alt_ids'].append(value)
            elif key=='is_obsolete':current['obsolete']=value=='true'
            elif key=='is_a':current['parents'].append(value.split()[0])
            elif key=='relationship' and value.startswith('part_of '):current['parents'].append(value.split()[1])
    finish()
    if not terms or version is None:raise ValueError('Dated nonempty go-basic ontology required')
    aliases={}
    for identifier,term in terms.items():
        if any(c in term['name'] for c in '\t\r\n'):raise ValueError('Safe ontology term names required')
        for alias in term['alt_ids']:
            if not re.fullmatch(r'GO:\d{7}',alias) or alias in aliases or alias in terms:
                raise ValueError('Unique exact ontology alternate IDs required')
            aliases[alias]=identifier
    active={key for key,t in terms.items() if not t['obsolete']};closure={};visiting=set()
    def ancestors(key):
        if key in closure:return closure[key]
        if key in visiting:raise ValueError('Acyclic go-basic parent graph required')
        visiting.add(key);result={key}
        for parent in terms[key]['parents']:
            parent=aliases.get(parent,parent)
            if parent not in active:raise ValueError('Every active parent must resolve to an active ontology term')
            if terms[parent]['namespace']!=terms[key]['namespace']:raise ValueError('No cross-aspect annotation propagation')
            result.update(ancestors(parent))
        visiting.remove(key);closure[key]=frozenset(result);return closure[key]
    for key in active:ancestors(key)
    return terms,aliases,closure,version


def human_go_bp(ontology,gaf):
    with Path(ontology).open(encoding='utf-8-sig') as stream:terms,aliases,ancestors,version=parse_go_basic(stream)
    groups=defaultdict(set);headers={};counts=Counter();unknown=Counter();evidence=Counter();checked=False
    opener=gzip.open if str(gaf).endswith('.gz') else open
    with opener(gaf,'rt',encoding='utf-8-sig') as stream:
        for raw in stream:
            if raw.startswith('!'):
                if checked:raise ValueError('GAF version headers must precede annotation rows')
                key,separator,value=raw[1:].strip().partition(': ')
                if separator:
                    if key in headers and headers[key]!=value:raise ValueError('Conflicting GAF headers')
                    headers[key]=value
                continue
            if not raw.strip():continue
            if not checked:
                declared=re.search(r'/releases/(\d{4}-\d{2}-\d{2})/',headers.get('go-version',''))
                if headers.get('gaf-version')!='2.2' or not headers.get('date-generated') or not declared or declared[1]!=version:
                    raise ValueError('GAF2.2 must explicitly match the dated ontology version')
                checked=True
            fields=raw.rstrip('\r\n').split('\t');counts['input_rows']+=1
            if len(fields)!=17:raise ValueError('Complete 17-column GAF2.2 rows required')
            if 'NOT' in fields[3].split('|'):counts['excluded_NOT']+=1;continue
            if fields[12].split('|')[0]!='taxon:9606':counts['excluded_nonhuman']+=1;continue
            if fields[8]!='P':counts['excluded_non_BP']+=1;continue
            symbol=fields[2]
            if not symbol or symbol=='-' or any(c.isspace() for c in symbol):counts['excluded_invalid_symbol']+=1;continue
            key=aliases.get(fields[4],fields[4])
            if key not in terms:counts['excluded_unknown_GO']+=1;unknown[fields[4]]+=1;continue
            if terms[key]['obsolete']:counts['excluded_obsolete_GO']+=1;continue
            if terms[key]['namespace']!='biological_process':raise ValueError('GAF BP aspect disagrees with matched ontology')
            for parent in ancestors[key]:groups[parent].add(symbol)
            counts['accepted_annotation_rows']+=1;evidence[fields[6]]+=1
    if not checked or not groups:raise ValueError('Nonempty version-matched human BP annotations required')
    audit={'ontology_version':version,'gaf_headers':headers,'counts':dict(counts),'unknown_GO_IDs':dict(unknown),
           'accepted_evidence_codes':dict(evidence),'all_upstream_evidence_codes_allowed':True,
           'propagation_relations':['is_a','part_of'],'regulates_relations_propagated':False,
           'obsolete_replacement_guessed':False,'symbol_alias_conversion':False,
           'human_primary_taxon':'taxon:9606','unique_nonempty_BP_terms':len(groups)}
    named={terms[key]['name']+' ('+key+')':(key,groups[key]) for key in sorted(groups)}
    return named,audit


def prepare_annotations(paths,specs,output):
    """Caller verifies immutable input hashes and Slurm before real-data use."""
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('New empty annotation output required; preserve earlier attempts')
    output.mkdir(parents=True,exist_ok=True)
    groups,audit=human_go_bp(paths['ontology'],paths['human_gaf'])
    target=output/'GO_BP-human-propagated.gmt'
    target.write_bytes(('\n'.join(name+'\t'+key+'\t'+'\t'.join(sorted(genes)) for name,(key,genes) in groups.items())+'\n').encode())
    entries=[{'name':'GO_BP','format':'gmt_symbol','version':'ontology:'+audit['ontology_version']+';GAF-generated:'+audit['gaf_headers']['date-generated'],
              'downloaded_at':specs['human_gaf']['downloaded_at'],'url':specs['human_gaf']['url'],'file':target.name,
              'size':target.stat().st_size,'sha256':sha256_file(target),'propagation_relations':['is_a','part_of'],
              'source_symbol_namespace':'Human UniProt GAF DB_Object_Symbol; exact matching only',
              'raw_resources':{k:specs[k] for k in ['ontology','human_gaf']}}]
    for key,name in [('reactome','Reactome'),('kegg','KEGG_2021_Human')]:
        spec=specs[key];p=output/(name+'.gmt');shutil.copyfile(paths[key],p)
        entries.append({'name':name,'format':'gmt_symbol','version':spec['version'],
                        'downloaded_at':spec['downloaded_at'],'url':spec['url'],'file':p.name,
                        'size':p.stat().st_size,'sha256':sha256_file(p),'source_provenance':spec['source_provenance']})
    (output/'GO-preparation-audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    manifest={'species':'Homo sapiens','databases':entries,'joint_BH_family':'All supplied databases x programs x tested terms within each original case',
              'original_Reactome_only_analysis_preserved':True,'resource_preparation_is_not_enrichment':True}
    (output/'annotation-manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
    return manifest,audit
