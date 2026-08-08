#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
THIS=Path(__file__).resolve().parent
sys.path.insert(0,str(THIS))
from aux_transfer_branches import LegacyV1TransferBranch, HierarchicalV2TransferBranch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--legacy_v1_checkpoint',default='')
    p.add_argument('--full_v2_checkpoint',default='')
    p.add_argument('--tier_ab_v2_checkpoint',default='')
    p.add_argument('--surface_atlas_v2',required=True)
    p.add_argument('--out',default='')
    args=p.parse_args()
    reports={}
    if args.legacy_v1_checkpoint:
        _,r=LegacyV1TransferBranch.from_checkpoint(args.legacy_v1_checkpoint,96)
        reports['legacy_v1']=r
    for name,path in [('full_v2',args.full_v2_checkpoint),('tier_ab_v2',args.tier_ab_v2_checkpoint)]:
        if path:
            _,r=HierarchicalV2TransferBranch.build_from_checkpoint(path,args.surface_atlas_v2,96,True)
            reports[name]=r
    text=json.dumps(reports,indent=2,default=str)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        Path(args.out).write_text(text)
    for name,r in reports.items():
        if r.get('n_loaded_tensors',0)<=0:
            raise RuntimeError('%s loaded zero tensors' % name)
        print('[OK]',name,'loaded',r.get('n_loaded_tensors'),'tensors and',r.get('n_loaded_parameters'),'parameters')

if __name__=='__main__': main()
