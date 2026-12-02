from pathlib import Path
import json
import logging
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite
from tqdm import tqdm

from utils.io import read_anndata
from utils.misc import dask_compute

logging.basicConfig(level=logging.INFO)

input_zarr = snakemake.input.zarr
output_tsv = snakemake.output.tsv
batches_txt = snakemake.input.batch
layer = snakemake.params.get('layer', 'X')
batch_key = snakemake.params.get('batch_key')

kwargs = dict(snakemake.params.get('scdblfinder', {}))


def coerce_logical_vector(values):
    return pd.Series(values).astype('boolean').tolist()


def to_json_value(value):
    if isinstance(value, (np.ndarray, pd.Series)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def harmonize_parameters(parameters, adata):
    normalized = dict(parameters)
    seed = normalized.pop('seed', 0)
    if 'xgboost_threads' in normalized:
        if normalized.get('BPPARAM') is not None:
            raise ValueError('Set only one of "xgboost_threads" and "BPPARAM".')
        # scDblFinder 1.26 takes the XGBoost thread count from the BPPARAM worker count
        normalized['BPPARAM'] = {'type': 'MulticoreParam', 'workers': int(normalized.pop('xgboost_threads'))}
    if 'n' in normalized:
        if normalized.get('artificialDoublets') is not None:
            raise ValueError('Set only one of "n" and "artificialDoublets".')
        normalized['artificialDoublets'] = normalized.pop('n')

    for name in ('clusters', 'samples', 'knownDoublets'):
        value = normalized.get(name)
        if isinstance(value, str):
            if value not in adata.obs.columns:
                raise ValueError(f'scDblFinder parameter "{name}" refers to missing obs column "{value}".')
            normalized[name] = adata.obs[value].tolist()
    if normalized.get('knownDoublets') is not None:
        normalized['knownDoublets'] = coerce_logical_vector(normalized['knownDoublets'])

    if isinstance(normalized.get('BNPARAM'), str):
        normalized['BNPARAM'] = {'type': normalized['BNPARAM']}
    normalized.setdefault('returnType', 'sce')

    output = {name: value for name, value in normalized.items() if value is not None}
    return output, int(seed)


def get_count_matrix(adata):
    counts = adata.X
    if counts is None:
        raise ValueError('The count matrix is empty.')
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(counts)
    return counts.tocsr()


def write_count_inputs(adata, output_dir):
    if not adata.obs_names.is_unique:
        raise ValueError('scDblFinder requires unique AnnData observation names.')
    if not adata.var_names.is_unique:
        raise ValueError('scDblFinder requires unique AnnData variable names.')
    if adata.n_obs == 0 or adata.n_vars < 2:
        raise ValueError('scDblFinder requires at least one cell and two features.')

    counts = get_count_matrix(adata)
    mmwrite(
        str(output_dir / 'counts.mtx'),
        counts.T,
        field='real',
        symmetry='general',
    )
    (output_dir / 'genes.tsv').write_text('\n'.join(adata.var_names.astype(str)) + '\n')
    pd.DataFrame({'barcode': adata.obs_names.astype(str)}).to_csv(
        output_dir / 'metadata.tsv',
        sep='\t',
        index=False,
    )


def run_scdblfinder(adata, batch, **parameters):
    rscript = shutil.which('Rscript')
    if rscript is None:
        raise RuntimeError('Rscript was not found in the scdblfinder environment.')

    normalized, seed = harmonize_parameters(parameters, adata)
    r_script = Path(__file__).with_name('scdblfinder.R')

    with TemporaryDirectory(prefix='scdblfinder_') as temporary_dir:
        temporary_path = Path(temporary_dir)
        output_file = temporary_path / 'scores.tsv'
        write_count_inputs(adata, temporary_path)
        (temporary_path / 'parameters.json').write_text(json.dumps(normalized, default=to_json_value))

        command = [
            rscript,
            str(r_script),
            str(temporary_path / 'counts.mtx'),
            str(temporary_path / 'genes.tsv'),
            str(temporary_path / 'metadata.tsv'),
            str(temporary_path / 'parameters.json'),
            str(seed),
            str(output_file),
        ]
        logging.info(f'Run scDblFinder on {adata.n_obs} cells in batch {batch}...')
        subprocess.run(command, check=True)
        return pd.read_table(output_file, index_col=0)


def run_method(
    adata,
    batch_key,
    batch,
    min_cells=100,
    **kwargs
):
    if batch_key in adata.obs.columns:
        adata = adata[adata.obs[batch_key].astype(str) == batch, :].copy()

    if adata.n_obs < min_cells:
        columns = ['scdblfinder_score', 'scdblfinder_prediction']
        return pd.DataFrame(index=adata.obs.index, columns=columns, dtype=float).fillna(0)

    adata = dask_compute(adata, verbose=False)
    scores = run_scdblfinder(adata, batch, **kwargs)
    scores = scores.reindex(adata.obs_names.astype(str))
    adata.obs['scdblfinder_score'] = scores['scdblfinder_score'].to_numpy()
    adata.obs['scdblfinder_prediction'] = scores['scdblfinder_prediction'].to_numpy()
    return adata.obs[['scdblfinder_score', 'scdblfinder_prediction']]


logging.info(f'Read {input_zarr}...')
adata = read_anndata(
    input_zarr,
    X=layer,
    obs='obs',
    backed=True,
    dask=True,
)

with open(batches_txt, 'r') as f:
    batches = [line.strip().split('\t')[0] for line in f if line.strip()]

if batch_key is not None:
    adata = adata[adata.obs[batch_key].astype(str).isin(batches), :].copy()
    adata = dask_compute(adata, layers='X')
    logging.info(f'Subset to {adata.n_obs} cells with specified batches.')

logging.info('Run scdblfinder...')
results = (
    run_method(adata, batch_key, batch, **kwargs)
    for batch in tqdm(batches, desc='Run scdblfinder', miniters=1)
)
df = pd.concat(results)

df.to_csv(output_tsv, sep='\t')
