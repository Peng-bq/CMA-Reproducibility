"""End-to-end contract tests on fabricated tensors. No real-scene assets are loaded."""

from cma_paths import workspace_root, resolve_asset_path, external_root
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import run_paired_ablation as run


class FakeFrozen(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.project = nn.Linear(16,64)
        self.head = nn.Linear(64,classes)
        self.calls = 0

    def forward_features(self, x):
        self.calls += 1
        return self.project(x.mean(dim=(2,3)))

    def classify_features(self, z):
        return self.head(z)


def fabricate(n, classes):
    rng = np.random.default_rng(19)
    clean = rng.normal(size=(n,16,3,3)).astype(np.float32)
    wave = np.linspace(400,1000,16,dtype=np.float32)
    return clean,wave,np.arange(n,dtype=np.int64)%classes


def synthetic_meta(n, y, condition_id=0):
    mask = np.ones((n,16),dtype=bool)
    if condition_id:
        for i in range(n):
            # Adjacent missing bands and separated missing bands share q.
            start = (condition_id+i)%8
            mask[i,[start,start+(1 if (i+condition_id)%2 else 4)]]=False
    return {"ids":np.asarray([f"toy:{i}:{condition_id}" for i in range(n)]),"mask":mask,"y":y}


def fake_train(backbone,b4):
    n=4
    x,wave,y=fabricate(n,backbone.head.out_features)
    records=[run.prepare_common_condition(backbone,b4,x,synthetic_meta(n,y,c),wave,4,"cpu")[0] for c in (0,1,2)]
    return {key:torch.from_numpy(np.concatenate([r[key] for r in records])) for key in ("z","d","base","y")}


def toy_schedule():
    # Mixed, entirely clean, entirely missing, and mixed again.
    return tuple(torch.tensor(r,dtype=torch.int64) for r in ([0,4,2,10],[0,1,2,3],[4,5,9,10],[1,5,3,11]))


class SyntheticContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.B4 = run.b4_type()
        # Function from the unchanged metrics source. staticmethod avoids binding self.
        cls.scoring = staticmethod(run.metrics_function())

    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = resolve_asset_path(self.workspace.name)

    def test_exact_whitelist_and_cli_reject_out_of_scope(self):
        def matrix():
            rows=[]
            for s,f,seed,a,b,updates in run.frozen_identity():
                n,v,_,_=run.SHAPES[s]
                rows.append(dict(scene_key=s,fold=f,seed=str(seed),arm=a,budget=b,optimization_updates=str(updates),
                                 train_centers=str(n),val_centers=str(v),batch_size="16",optimizer="AdamW",
                                 learning_rate="0.001",weight_decay="0.0001",adapter_nominal_parameters="2176",
                                 expected_initial_adapter_tensor_sha256=run.INITIAL_SHA,reader_sha256=run.READER_SHA,
                                 current_fit_ready="false",execution_authorized="false"))
            return rows
        self.assertEqual(set(run.validate_matrix(matrix())),set(run.SCENES))
        for key,value in (("scene_key","hanchuan"),("fold","rep_fold_2"),("seed","20260912"),("arm","B4"),
                          ("budget","missing_exposure"),("optimization_updates","4801")):
            rows=matrix()
            rows[0][key]=value
            with self.assertRaises(ValueError):
                run.validate_matrix(rows)
        rows=matrix()
        with self.assertRaises(ValueError):
            run.validate_matrix(rows[:3])
        with patch.object(run,"preflight",side_effect=AssertionError("real preflight called")):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    run.main(["--dry-run","--scene","ordinary"])
                self.assertEqual(error.exception.code,2)

    def test_no_approved_file_no_execute_authorization_validation(self):
        with self.assertRaises(ValueError):
            run.authorization(None,self.root)
        parent=self.root/"authorizations"
        parent.mkdir()
        path=parent/"toy-approval.json"
        with self.assertRaises((ValueError,FileNotFoundError)):
            run.authorization(path,self.root)
        path.write_text("{}",encoding="utf-8")
        with self.assertRaises(ValueError):
            run.authorization(path,self.root)
        trusted = {"decision":"AUTHORIZE_EXECUTION","protocol_id":run.PROTOCOL,
                   "protocol_sha256":run.FREEZE["protocol_v1.md"],"matrix_sha256":run.FREEZE["experiment_matrix.csv"],
                   "evaluation_sha256":run.FREEZE["evaluation_protocol.md"],"runner_sha256":run.sha(resolve_asset_path(run.__file__).read_bytes()),
                   "scenes":list(run.SCENES),"arms":list(run.ARMS),"fold":run.FOLD,"seed":run.SEED,
                   "budget":run.BUDGET,"steps_per_arm":run.STEPS,"run_id":"toy-approval"}
        path.write_text(json.dumps(trusted),encoding="utf-8")
        self.assertEqual(run.authorization(path,self.root),trusted)
        for key,value in (("protocol_sha256","0"*64),("runner_sha256","0"*64),("seed",20260912),
                          ("scenes",["honghu"]),("steps_per_arm",4801)):
            path.write_text(json.dumps(trusted|{key:value}),encoding="utf-8")
            with self.assertRaises(ValueError):
                run.authorization(path,self.root)

    def test_tensor_archive_synthetic_allowlist_and_invalid_archive(self):
        payload=io.BytesIO()
        torch.save({"z":torch.arange(8,dtype=torch.float32)},payload)
        self.assertTrue(run.tensor_zip(payload.getvalue())["z"].equal(torch.arange(8,dtype=torch.float32)))
        bad=io.BytesIO()
        with run.ZipFile(bad,"w") as archive:
            archive.writestr("unsafe/data.pkl",b"invalid")
            archive.writestr("unsafe/extra",b"unexpected")
        with self.assertRaises(ValueError):
            run.tensor_zip(bad.getvalue())

    def test_descriptor_copy_masks_slots_without_mutating_input(self):
        source=torch.tensor([[0.0,0.0,0.0],[0.5,0.25,0.125],[0.5,0.125,0.25]],dtype=torch.float32)
        before=run.tensor_sha(source)
        self.assertIs(run.arm_descriptor(source,"D3"),source)
        a=run.arm_descriptor(source,"q-only")
        self.assertNotEqual(a.data_ptr(),source.data_ptr())
        self.assertEqual(run.tensor_sha(a[:,0]),run.tensor_sha(source[:,0]))
        self.assertTrue((a[:,1:]==0).all().item())
        self.assertEqual(before,run.tensor_sha(source))
        with self.assertRaises(ValueError):
            run.arm_descriptor(source,"B5")

    def test_actual_b4_fit_equal_initial_values_order_and_clean_adamw_update(self):
        base=FakeFrozen(3).requires_grad_(False).eval()
        initial=run.initial_state()
        models,optimizers=run.make_pair(base,self.B4,initial)
        data=fake_train(base,self.B4)
        common_schedule=toy_schedule()
        hashes={k:run.tensor_sha(v) for k,v in data.items()}
        expected=run.schedule_evidence(common_schedule,data["d"],4)
        steps=[]
        for arm in run.ARMS:
            self.assertEqual(run.state_sha(models[arm].adapter),run.INITIAL_SHA)
            self.assertIs(models[arm].backbone,base)
            self.assertFalse(optimizers[arm].state)
            with torch.no_grad():
                first=common_schedule[0]
                score=models[arm].from_features(data["z"][first],
                       run.arm_descriptor(data["d"],arm)[first],data["base"][first])
                expected_ce=F.cross_entropy(score,data["y"][first],reduction="none").mean().item()
            trace=io.StringIO()
            original_step=optimizers[arm].step
            grads_zero=[]

            def tracked_step():
                grads_zero.append(all(p.grad is not None and (p.grad==0).all().item()
                                      for p in models[arm].adapter.parameters()))
                return original_step()

            with patch.object(optimizers[arm],"step",side_effect=tracked_step):
                actual=run.fit(models[arm],optimizers[arm],data,arm,common_schedule,4,trace)
            first_event=json.loads(trace.getvalue().splitlines()[0])
            self.assertEqual(first_event["loss"],expected_ce)
            self.assertEqual(actual,expected)
            self.assertEqual(len(grads_zero),4)
            self.assertTrue(grads_zero[1])
            self.assertFalse(grads_zero[0])
            self.assertTrue(all(int(s["step"].item())==4 for s in optimizers[arm].state.values()))
            self.assertEqual(actual["all_clean_batches"],1)
            steps.append(actual["batch_schedule_sha256"])
        self.assertEqual(steps[0],steps[1])
        self.assertEqual(hashes,{k:run.tensor_sha(v) for k,v in data.items()})
        left,right=(optimizers[a] for a in run.ARMS)
        for l,r in zip(left.state.values(),right.state.values()):
            self.assertNotEqual(l["exp_avg"].data_ptr(),r["exp_avg"].data_ptr())
            self.assertNotEqual(l["exp_avg_sq"].data_ptr(),r["exp_avg_sq"].data_ptr())
        unused=models["q-only"].adapter[0].weight.grad[:,65:]
        self.assertTrue((unused==0).all().item())

    def test_common_val_single_frozen_pass_and_full_recorded_evaluation(self):
        rows=[]
        for scene in run.SCENES:
            classes=run.SHAPES[scene][3]
            base=FakeFrozen(classes).requires_grad_(False).eval()
            models,_=run.make_pair(base,self.B4,run.initial_state())
            # Non-zero residual weights make the clean bypass test meaningful.
            for model in models.values():
                with torch.no_grad():
                    model.adapter[-1].weight.fill_(0.02)
            x,wave,y=fabricate(classes+1,classes)
            out=self.root/f"cache-{scene}"
            out.mkdir()
            records={}
            total=0
            for k,condition in enumerate(run.conditions(scene)):
                arrays,input_sha=run.prepare_common_condition(base,self.B4,x,synthetic_meta(len(x),y,k),wave,8,"cpu")
                total+=len(arrays["batch_boundaries"])
                self.assertEqual(base.calls,total)
                file=out/f"{condition}.npz"
                records[condition]=run.persist_common(file,arrays,condition,"toy-frozen",{"input_sha256":input_sha})
                self.assertEqual(records[condition]["mask_sha256"],run.array_sha(arrays["mask"]))
            clean_calls={arm:0 for arm in run.ARMS}
            clean_file=out/"clean.npz"
            shared=run.open_common(clean_file,records["clean"])
            self.assertTrue(all(not v.flags.writeable for v in shared.values()))
            handles=[]
            for arm,model in models.items():
                def count_adapter(_module,_args,_result,a=arm):
                    clean_calls[a]+=1
                handles.append(model.adapter.register_forward_hook(count_adapter))
            values=run.eval_shared(models,shared,"cpu")
            for h in handles:
                h.remove()
            self.assertEqual(clean_calls,{"q-only":0,"D3":0})
            for arm in run.ARMS:
                self.assertEqual(values[arm].tobytes(),values["F0"].tobytes())
            run.evaluate_scene(self.root,scene,out,records,models,"cpu",self.scoring,rows)
            self.assertEqual(base.calls,total)
            self.assertTrue((self.root/"predictions"/scene/"clean.npz").is_file())
        groups,summary=run.evaluation_summary(rows)
        self.assertEqual(len(rows),24)
        self.assertEqual(len(groups),15)
        self.assertFalse(summary["clean_issues"])
        self.assertIn(summary["decision"],("PRACTICAL_JOINT_INCREMENT","INCREMENT_NOT_ESTABLISHED"))
        self.assertIn("Held-out three families",{r["group"] for r in groups})
        self.assertTrue(all("q-only_aa" in r and "D3_kappa" in r and "delta_struct_pp" in r
                            and "common_val_sha256" in r for r in rows))
        run.write_csv(self.root/"conditions.csv",rows)
        run.write_csv(self.root/"groups.csv",groups)
        run.write_json(self.root/"decision.json",summary)
        self.assertEqual(len((self.root/"conditions.csv").read_text(encoding="utf-8-sig").splitlines()),25)
        self.assertEqual(run.evaluation_summary(rows[:-1])[1]["decision"],"INCOMPLETE_PAIRED_COVERAGE")

    def test_exact_group_weights_harm_guard_and_negative_results(self):
        # Exact data exercise the acceptance calculation independently of toy fitting.
        rows=[]
        for scene in run.SCENES:
            for condition in run.conditions(scene):
                delta=0.0 if condition=="clean" else 2.0 if condition in run.EDGES else 1.0
                row={"scene":scene,"condition":condition,"delta_struct_pp":delta,"samples":100}
                for arm in ("F0",*run.ARMS):
                    row[f"{arm}_correct"]=50
                    row[f"{arm}_oa"]=50.0
                    row[f"{arm}_aa"]=60.0
                    row[f"{arm}_kappa"]=0.1
                row["D3_oa"]+=delta
                row["D3_correct"]+=int(delta)
                for arm in run.ARMS:
                    row[f"{arm}_harm"]=0
                    row[f"{arm}_recovery_pp"]=delta if arm=="D3" else 0.0
                    row[f"{arm}_bitwise_equal_to_F0"]=condition=="clean"
                    row[f"{arm}_flip_count"]=0
                rows.append(row)
        groups,summary=run.evaluation_summary(rows)
        self.assertAlmostEqual(summary["primary_delta_pp"],4/3)
        self.assertAlmostEqual(next(x["delta_struct_pp"] for x in groups
                                    if x["scene"]=="equal_scene_mean" and x["group"]=="Held-out five conditions"),1.6)
        self.assertEqual(summary["decision"],"PRACTICAL_JOINT_INCREMENT")
        for row in rows:
            if row["scene"]=="honghu" and row["condition"]==run.ABSORPTION["honghu"]:
                row["D3_harm"]=15
            if row["scene"]=="salinas" and row["condition"]=="random_drop_30":
                row["delta_struct_pp"]=-2.0
                row["D3_recovery_pp"]=-2.0
                row["D3_correct"]=48
        summary=run.evaluation_summary(rows)[1]
        self.assertEqual(summary["decision"],"INCREMENT_NOT_ESTABLISHED")
        self.assertTrue(summary["negative_structure_conditions"])
        self.assertTrue(summary["negative_transfer_conditions"]["D3"])
        for row in rows:
            delta=int(row["condition"]!="clean")
            row["D3_correct"]=50+delta
            row["D3_recovery_pp"]=row["delta_struct_pp"]=float(delta)
            row["D3_harm"]=0
        boundary=run.evaluation_summary(rows)[1]
        self.assertEqual(boundary["primary_delta_pp"],1.0)
        self.assertEqual(boundary["decision"],"PRACTICAL_JOINT_INCREMENT")

    def test_existing_guard_rejects_unapproved_spans_on_fake_raster(self):
        class ToyRaster:
            def __init__(self,path):
                self.path=path
                self.shape=(10,10,16)

            def _open(self):
                raise AssertionError("never open a raster in synthetic validation")

            def _row_span(self, _stream, _band, _row, first,last):
                return np.zeros(last-first+1,dtype=np.float32)

        metas={scene:{f:{"header":str(run.ROOT/"data"/f"{scene}_{f}.hdr"),
                          "binary_path":str(run.ROOT/"data"/f"{scene}_{f}.fake")}
                      for f in ("cube","label")} for scene in run.SCENES}
        guard=run.scoped_guard({"scene_metadata":metas},ToyRaster)
        cube=ToyRaster(resolve_asset_path(metas["honghu"]["cube"]["binary_path"]))
        gt=ToyRaster(resolve_asset_path(metas["honghu"]["label"]["binary_path"]))
        with self.assertRaises(ValueError):
            guard.span(cube,None,0,2,1,1)
        with guard.window("honghu","val_patch",{2:{1,2}}):
            self.assertEqual(guard.span(cube,None,0,2,1,2).nbytes,8)
            with self.assertRaises(ValueError):
                guard.span(cube,None,0,2,1,3)
            with self.assertRaises(ValueError):
                guard.span(gt,None,0,2,1,2)
            with self.assertRaises(ValueError):
                guard.audit_open("open",(str(run.ROOT/"data/sealed_test.fake"),"r",0))


def run_synthetic_suite():
    torch.set_num_threads(1)
    tests=unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticContracts)
    buffer=io.StringIO()
    answers=unittest.TextTestRunner(stream=buffer,verbosity=2).run(tests)
    return {"status":"PASS" if answers.wasSuccessful() else "FAIL",
            "tests_run":answers.testsRun,
            "failures":[{"test":str(test),"details":detail} for test,detail in answers.failures],
            "errors":[{"test":str(test),"details":detail} for test,detail in answers.errors],
            "test_transcript":buffer.getvalue(),"real_raster_reads":0,"real_frozen_forwards":0,
            "real_checkpoints_loaded":0,"historical_train_caches_loaded":0,"real_optimizer_updates":0}


if __name__=="__main__":
    result=run_synthetic_suite()
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["status"]=="PASS" else 1)
