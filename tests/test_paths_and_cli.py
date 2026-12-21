"""Engineering contract checks for the new path/dispatch layer."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cma_paths import CODE_ROOT, resolve_asset_path, workspace_root
from cma.cli import init_workspace, plan

class PathsAndCLI(unittest.TestCase):
    def test_prefix_and_code_config_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            data=root/'external-data'
            (root/'local_paths.json').write_text(json.dumps({'prefixes':{'/previous/project':'${CMA_WORKSPACE}','/previous/project/data':str(data)}}),encoding='utf-8')
            with patch.dict(os.environ,{'CMA_WORKSPACE_ROOT':str(root),'CMA_PATH_MAP':''}):
                self.assertEqual(workspace_root(),root)
                self.assertEqual(resolve_asset_path('/previous/project/data/scene.hdr'),data/'scene.hdr')
                self.assertEqual(resolve_asset_path('/previous/project/runs/a.pt'),root/'runs/a.pt')
                self.assertEqual(resolve_asset_path(root/'scripts/descriptor_binary_final.py'),CODE_ROOT/'scripts/descriptor_binary_final.py')
                rel=Path('configs/dataset/whu_hi_hanchuan.yaml')
                self.assertEqual(resolve_asset_path(root/rel),CODE_ROOT/rel)
                (root/rel).parent.mkdir(parents=True);(root/rel).write_text('local config',encoding='utf-8')
                self.assertEqual(resolve_asset_path(root/rel),root/rel)

    def test_workspace_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run'
            self.assertEqual(init_workspace(root)['status'],'CREATED')
            marker=(root/'.cma_workspace').read_bytes()
            with self.assertRaises(ValueError):init_workspace(root)
            self.assertEqual(marker,(root/'.cma_workspace').read_bytes())

    def test_dispatch_keeps_architecture_specific_arguments(self):
        root=Path('workspace')
        cm=plan('centermamba','train',root,['--max-units','1'])
        sf=plan('spectralformer','evaluate',root,[])
        ss=plan('ssrn8','train',root,[])
        self.assertEqual(cm[-4:],['--train','d3','--max-units','1'])
        self.assertEqual(sf[-4:],['--arch','spectralformer','--mode','evaluate'])
        self.assertEqual(ss[-4:],['--arch','ssrn8','--mode','train'])
        with self.assertRaises(ValueError):plan('ssrn8','initialize',root,[])

if __name__=='__main__':unittest.main()
