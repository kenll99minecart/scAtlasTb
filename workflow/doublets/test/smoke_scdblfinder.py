import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite


def check_scores(output_file, barcodes, indexed=False, skip_small=True):
    scores = pd.read_table(output_file, index_col=0 if indexed else None)
    if indexed:
        assert list(scores.columns) == ['scdblfinder_score', 'scdblfinder_prediction']
        output_barcodes = scores.index
    else:
        assert list(scores.columns) == ['barcode', 'scdblfinder_score', 'scdblfinder_prediction']
        output_barcodes = scores['barcode']
    assert len(scores) == len(barcodes)
    assert set(output_barcodes) == set(barcodes)
    large_barcodes = barcodes[:120] if skip_small else barcodes
    assert scores.loc[output_barcodes.isin(large_barcodes), 'scdblfinder_score'].notna().all()
    if skip_small:
        small_barcodes = barcodes[120:]
        assert (scores.loc[output_barcodes.isin(small_barcodes), 'scdblfinder_score'] == 0).all()
        assert not scores.loc[output_barcodes.isin(small_barcodes), 'scdblfinder_prediction'].any()


def run_python_bridge(counts, barcodes, genes, parameters):
    workflow_dir = Path(__file__).parents[2]
    script = workflow_dir / 'doublets' / 'scripts' / 'scdblfinder.py'
    sys.path.insert(0, str(workflow_dir))

    with TemporaryDirectory(prefix='scdblfinder_bridge_') as temporary_dir:
        temporary_path = Path(temporary_dir)
        input_file = temporary_path / 'input.h5ad'
        batch_file = temporary_path / 'batches.txt'
        output_file = temporary_path / 'scores.tsv'
        adata = ad.AnnData(
            X=counts,
            obs=pd.DataFrame({
                'batch': ['large'] * 120 + ['small'] * 60,
                'known_doublet': [True] + [False] * 179,
            }, index=barcodes),
            var=pd.DataFrame(index=genes),
        )
        adata.write_h5ad(input_file)
        batch_file.write_text('large\nsmall\n')
        snakemake = SimpleNamespace(
            input=SimpleNamespace(zarr=str(input_file), batch=str(batch_file)),
            output=SimpleNamespace(tsv=str(output_file)),
            params={'layer': 'X', 'batch_key': 'batch', 'scdblfinder': parameters},
            threads=1,
        )
        runpy.run_path(str(script), init_globals={'snakemake': snakemake}, run_name='__main__')
        check_scores(output_file, barcodes, indexed=True)


def main():
    rscript = os.environ.get('RSCRIPT', 'Rscript')
    script = Path(__file__).parents[1] / 'scripts' / 'scdblfinder.R'
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.poisson(0.2, size=(180, 60)))
    barcodes = [f'cell_{index}' for index in range(counts.shape[0])]
    genes = [f'gene_{index}' for index in range(counts.shape[1])]
    metadata = pd.DataFrame({'barcode': barcodes})
    r_parameters = {
        'nfeatures': 60,
        'dims': 10,
        'k': 5,
        'artificialDoublets': 100,
        'knownDoublets': [True] + [False] * 179,
        'score': 'ratio',
        'iter': 1,
        'verbose': False,
        'resamp': 0.25,
        'halfSize': 0.25,
        'adjustSize': 0.25,
        'selMode': 'proportional',
        'n.meta.cells': 2,
        'meta.triplets': True,
        'trim.q': [0.05, 0.95],
        'returnType': 'sce',
    }
    python_parameters = dict(r_parameters)
    python_parameters['n'] = python_parameters.pop('artificialDoublets')
    python_parameters['knownDoublets'] = 'known_doublet'
    python_parameters['xgboost_threads'] = 2

    with TemporaryDirectory(prefix='scdblfinder_smoke_') as temporary_dir:
        temporary_path = Path(temporary_dir)
        mmwrite(str(temporary_path / 'counts.mtx'), counts.T, field='real')
        (temporary_path / 'genes.tsv').write_text('\n'.join(genes) + '\n')
        metadata.to_csv(temporary_path / 'metadata.tsv', sep='\t', index=False)
        (temporary_path / 'parameters.json').write_text(json.dumps(r_parameters))
        output_file = temporary_path / 'scores.tsv'

        subprocess.run([
            rscript,
            str(script),
            str(temporary_path / 'counts.mtx'),
            str(temporary_path / 'genes.tsv'),
            str(temporary_path / 'metadata.tsv'),
            str(temporary_path / 'parameters.json'),
            '0',
            str(output_file),
        ], check=True)

        check_scores(output_file, barcodes, skip_small=False)

    os.environ['PATH'] = str(Path(rscript).parent) + os.pathsep + os.environ['PATH']
    run_python_bridge(counts, barcodes, genes, python_parameters)

    print('scDblFinder smoke test passed.')


if __name__ == '__main__':
    main()
