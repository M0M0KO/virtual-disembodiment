from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from virtual_disembodiment.run_io import atomic_json,code_inventory,object_hash,read_json,utcnow
from virtual_disembodiment.retrospective_protocol import create_intake
from virtual_disembodiment.real_data import prepare_dose


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/retrospective.json')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); output=args.output.resolve()
    if not output.is_relative_to(ROOT/'results'):
        p.error('real pipeline outputs must be under this project results/')
    config=read_json(args.config)
    manifest=create_intake(ROOT,config,output/'intake')
    inventory=code_inventory(ROOT)
    dependencies={'src/virtual_disembodiment/'+name for name in
                  ('run_io.py','retrospective_protocol.py','real_signals.py','real_data.py','splits.py')}
    dependencies.add('scripts/prepare_retrospective.py')
    data_inventory={name:value for name,value in inventory.items() if name in dependencies}
    atomic_json(output/'executed-preprocessing-code.json',data_inventory)
    prepare_dose(ROOT,manifest,config,output/'preprocessing',object_hash(data_inventory))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
