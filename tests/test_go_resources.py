import gzip,hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from emfm.evaluation.program_evidence.go_resources import parse_go_basic,human_go_bp,prepare_annotations
from emfm.evaluation.program_evidence.annotations import frozen_annotations


def ontology():
    return '''format-version: 1.2
data-version: releases/2026-07-26

[Term]
id: GO:0000001
name: biological process root
namespace: biological_process

[Term]
id: GO:0000002
name: process A
namespace: biological_process
is_a: GO:0000001 ! root

[Term]
id: GO:0000003
name: process B
namespace: biological_process
alt_id: GO:9999999
relationship: part_of GO:0000002 ! process A

[Term]
id: GO:0000004
name: regulator C
namespace: biological_process
is_a: GO:0000001 ! root
relationship: regulates GO:0000003 ! process B

[Term]
id: GO:0000005
name: obsolete process
namespace: biological_process
is_obsolete: true

[Term]
id: GO:0000006
name: molecular function
namespace: molecular_function
'''


def gaf_row(symbol='GENE1',go='GO:0000003',qualifier='involved_in',taxon='taxon:9606',aspect='P'):
    return '\t'.join(['UniProtKB','P00001',symbol,qualifier,go,'PMID:1','IDA','',aspect,'name','','protein',taxon,'20260728','UniProt','',''])+'\n'


def write_inputs(root,rows,version='2026-07-26'):
    obo=root/'test.obo';obo.write_text(ontology(),encoding='utf-8')
    gaf=root/'test.gaf.gz'
    with gzip.open(gaf,'wt',encoding='utf-8') as stream:
        stream.write('!gaf-version: 2.2\n!date-generated: 2026-07-28\n!go-version: http://purl.obolibrary.org/obo/go/releases/'+version+'/extensions/go-plus.ofn\n'+''.join(rows))
    return obo,gaf


class GOResourceTests(unittest.TestCase):
    def test_only_is_a_and_part_of_propagate_and_exact_alt_ids_resolve(self):
        terms,aliases,closure,version=parse_go_basic(ontology().splitlines())
        self.assertEqual(version,'2026-07-26');self.assertEqual(aliases['GO:9999999'],'GO:0000003')
        self.assertEqual(closure['GO:0000003'],{'GO:0000001','GO:0000002','GO:0000003'})
        self.assertEqual(closure['GO:0000004'],{'GO:0000001','GO:0000004'})
        self.assertNotIn('GO:0000005',closure)

    def test_human_positive_BP_filters_and_duplicate_annotations_are_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            obo,gaf=write_inputs(Path(directory),[gaf_row(),gaf_row(),gaf_row('GENE2','GO:9999999'),
                gaf_row('NO','GO:0000003','NOT|involved_in'),gaf_row('Mouse',taxon='taxon:10090'),
                gaf_row('MF','GO:0000006',aspect='F'),gaf_row('OLD','GO:0000005'),gaf_row('UNKNOWN','GO:1234567'),
                gaf_row('REGULATOR','GO:0000004')])
            groups,audit=human_go_bp(obo,gaf)
        self.assertEqual(groups['process B (GO:0000003)'][1],{'GENE1','GENE2'})
        self.assertEqual(groups['process A (GO:0000002)'][1],{'GENE1','GENE2'})
        self.assertEqual(groups['regulator C (GO:0000004)'][1],{'REGULATOR'})
        for reason in ['NOT','nonhuman','non_BP','obsolete_GO','unknown_GO']:self.assertEqual(audit['counts']['excluded_'+reason],1)
        self.assertEqual(audit['counts']['accepted_annotation_rows'],4)
        self.assertEqual(audit['unknown_GO_IDs'],{'GO:1234567':1})

    def test_mismatched_or_missing_version_and_malformed_GAF_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);obo,gaf=write_inputs(root,[gaf_row()],version='2026-07-25')
            with self.assertRaisesRegex(ValueError,'explicitly match'):human_go_bp(obo,gaf)
            obo,gaf=write_inputs(root,['incomplete\trow\n'])
            with self.assertRaisesRegex(ValueError,'17-column'):human_go_bp(obo,gaf)
            with gzip.open(gaf,'wt',encoding='utf-8') as stream:stream.write(gaf_row())
            with self.assertRaisesRegex(ValueError,'explicitly match'):human_go_bp(obo,gaf)

    def test_invalid_graphs_are_not_silently_repaired(self):
        examples=[ontology().replace('is_a: GO:0000001 ! root','is_a: GO:0000003 ! cycle',1),
                  ontology().replace('part_of GO:0000002','part_of GO:1234567'),
                  ontology().replace('part_of GO:0000002','part_of GO:0000006'),
                  ontology().replace('alt_id: GO:9999999','alt_id: GO:0000002')]
        for text in examples:
            with self.subTest(text=text[-80:]),self.assertRaises(ValueError):parse_go_basic(text.splitlines())

    def test_aspect_mismatch_and_empty_human_annotations_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);obo,gaf=write_inputs(root,[gaf_row(go='GO:0000006')])
            with self.assertRaisesRegex(ValueError,'aspect disagrees'):human_go_bp(obo,gaf)
            obo,gaf=write_inputs(root,[gaf_row(taxon='taxon:10090')])
            with self.assertRaisesRegex(ValueError,'Nonempty'):human_go_bp(obo,gaf)

    def test_prepared_manifest_roundtrip_is_deterministic_and_preserves_raw_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);obo,gaf=write_inputs(root,[gaf_row(),gaf_row('GENE2','GO:0000004')])
            paths={'ontology':obo,'human_gaf':gaf}
            for key in ['reactome','kegg']:
                paths[key]=root/(key+'.gmt');paths[key].write_bytes(b'pathway\tstable-id\tGENE1\tGENE2\n')
            before={key:p.read_bytes() for key,p in paths.items()}
            specs={key:{'downloaded_at':'2026-12-08T00:00:00Z','url':'https://example.test/'+key,'version':'tiny',
                        'source_provenance':'Synthetic only','size':len(before[key]),'sha256':hashlib.sha256(before[key]).hexdigest()} for key in paths}
            for label in ['one','two']:
                output=root/label;manifest,audit=prepare_annotations(paths,specs,output)
                path=output/'annotation-manifest.json';databases,records=frozen_annotations(path,hashlib.sha256(path.read_bytes()).hexdigest(),output)
                self.assertEqual(set(databases),{'GO_BP','Reactome','KEGG_2021_Human'})
                self.assertEqual(databases['GO_BP']['process B (GO:0000003)'],{'GENE1'})
            self.assertEqual((root/'one/annotation-manifest.json').read_bytes(),(root/'two/annotation-manifest.json').read_bytes())
            self.assertEqual((root/'one/GO_BP-human-propagated.gmt').read_bytes(),(root/'two/GO_BP-human-propagated.gmt').read_bytes())
            for key,p in paths.items():self.assertEqual(p.read_bytes(),before[key])
            with self.assertRaisesRegex(ValueError,'New empty'):prepare_annotations(paths,specs,root/'one')

    def test_real_annotation_cli_requires_slurm_before_input_reads(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'scripts/program_evidence/prepare_annotations.py','--resource-root',directory,
                '--storage-root',directory,'--expected-source','a'*40,'--run-id','tiny'],env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_optional_missing_acquisition_keeps_default_off_and_rejects_corrupt_snapshot(self):
        import importlib.util
        import io
        import shutil
        from contextlib import redirect_stdout
        from unittest.mock import patch
        entry=Path('scripts/program_evidence/prepare_annotations.py').absolute()
        spec=importlib.util.spec_from_file_location('tiny_go_prepare',entry)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for acquire,corrupt,http1 in [(False,False,False),(True,False,False),(True,True,False),(True,False,True),(True,True,True)]:
            with self.subTest(acquire=acquire,corrupt=corrupt,http1=http1),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);obo,gaf=write_inputs(root,[gaf_row()])
                sources={'ontology':obo,'human_gaf':gaf}
                for key in ['reactome','kegg']:
                    sources[key]=root/(key+'.gmt');sources[key].write_bytes(b'pathway\tstable-id\tGENE1\n')
                payload={key:path.read_bytes() for key,path in sources.items()}
                cache=root/'cache/input';cache.mkdir(parents=True)
                for key in ['reactome','kegg']:shutil.copyfile(sources[key],cache/sources[key].name)
                resources={key:{'file':path.name,'url':'https://example.test/'+key,'size':len(payload[key]),
                    'sha256':hashlib.sha256(payload[key]).hexdigest(),'version':'tiny','downloaded_at':'2026-12-08T00:00:00Z',
                    'source_provenance':'Synthetic only'} for key,path in sources.items()}
                plan=root/'raw.json';plan.write_text(json.dumps({'schema_version':1,'species':'Homo sapiens','resources':resources}))
                output=root/'output';output.mkdir()
                args=['prepare','--raw-manifest',str(plan),'--resource-root',str(cache),'--storage-root',str(root),
                      '--expected-source','a'*40,'--run-id','unit']+(['--acquire-missing'] if acquire else [])
                if http1:args+=['--http1-only','--chunk-bytes','64','--range-seconds','45']
                def fetch(url,start,end,total,**kwargs):
                    expected={'proxy_url':'socks5h://127.0.0.1:1080','max_time':45 if http1 else 60,'retries':1}
                    if http1:expected['http1_only']=True;self.assertLessEqual(end-start+1,64)
                    self.assertEqual(kwargs,expected)
                    data=payload[url.rsplit('/',1)[1]];self.assertEqual(total,len(data))
                    return b'x'*(end-start+1) if corrupt else data[start:end+1]
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}), \
                     patch('sys.argv',args), \
                     patch('emfm.infrastructure.persistent_workspace.validated_persistent_root',return_value=root), \
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})), \
                     patch('emfm.infrastructure.external_baselines.resources.network_health',return_value={'http_status':'200'}) as health, \
                     patch('emfm.data.download.curl_chunk',side_effect=fetch) as request,redirect_stdout(io.StringIO()):
                    if not acquire:
                        with self.assertRaises(FileNotFoundError):module.main()
                        health.assert_not_called();request.assert_not_called()
                    elif corrupt:
                        with self.assertRaisesRegex(ValueError,'whole-file'):module.main()
                        self.assertFalse((cache/obo.name).exists())
                        self.assertTrue((cache/(obo.name+'.partial')).exists())
                        self.assertFalse((output/'completed.json').exists())
                    else:
                        module.main()
                        self.assertEqual(request.call_count,sum((len(payload[k])+63)//64 for k in ['ontology','human_gaf']) if http1 else 2)
                        done=json.loads((output/'completed.json').read_text())
                        self.assertTrue(done['complete']);self.assertTrue(done['acquire_missing'])
                        self.assertEqual(done['ontology_version'],'2026-07-26')
                        self.assertEqual(done.get('http1_only',False),http1)
                        manifest=Path(done['cache'])/'annotation-manifest.json'
                        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(),done['annotation_manifest_sha256'])
                        self.assertTrue((output/'GO_BP-human-propagated.gmt').exists())
                    if acquire:health.assert_called_once_with(attempts=3,direct_socks=True)


if __name__=='__main__':unittest.main()
