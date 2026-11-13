import pickle

import numpy as np
from scipy.sparse import bsr_matrix

from darts.models.darts_model import DartsModel


def check_jacobian(m: DartsModel):
    '''
    Check the current jacobian and rhs from the engine for NaN values.
    :param m: model instance
    :return:
    '''
    # get current jacobian and rhs from the engine
    np.asarray(m.physics.engine.jac_rows)
    np.asarray(m.physics.engine.jac_cols)
    np.asarray(m.physics.engine.jac_diags)
    jac_vals = np.asarray(m.physics.engine.jac_vals)

    m.reservoir.mesh.n_res_blocks * m.physics.n_vars
    rhs = np.array(m.physics.engine.RHS, copy=False)

    has_nan = np.isnan(jac_vals).any()
    assert not has_nan, 'jac_vals has nan'

    has_nan = np.isnan(rhs).any()
    if has_nan:
        nan_indices = np.where(np.isnan(rhs))
        print("rhs indices with nan values:", nan_indices)
    assert not has_nan, 'rhs has nan'


def write_jacobian_to_pkl(m: DartsModel, filename: str):
    # get current jacobian and rhs from the engine
    jac_rows = np.asarray(m.physics.engine.jac_rows)
    jac_cols = np.asarray(m.physics.engine.jac_cols)
    jac_diag = np.asarray(m.physics.engine.jac_diags)
    jac_vals = np.asarray(m.physics.engine.jac_vals)

    n_res = m.reservoir.mesh.n_res_blocks * m.physics.n_vars
    rhs = np.array(m.physics.engine.RHS, copy=False)[:n_res]

    # make a dictionary
    jac = {
        'rows': jac_rows,
        'cols': jac_cols,
        'diag': jac_diag,
        'vals': jac_vals,
        'rhs': rhs,
    }

    # save to PKL file
    with open(filename, 'wb') as f:
        pickle.dump(jac, f)


def read_jacobian_from_pkl(m, filename):
    # load pkl to dict
    with open(filename, 'rb') as f:
        j = pickle.load(f)

    # extract arrays from dict
    jac_rows = j['rows']
    jac_cols = j['cols']
    j['diag']
    jac_vals = j['vals']
    j['rhs']
    nonzeros = jac_cols.size
    b = int(np.sqrt(jac_vals.size / nonzeros))
    jac_vals = jac_vals.reshape(nonzeros, b, b)

    # create scipy matrix from arrays
    mat = bsr_matrix((jac_vals, jac_cols, jac_rows))
    return mat


def read_jacobian_from_csr(filename: str) -> bsr_matrix:
    '''
    Read a Jacobian written by the engine with print_linear_system = True. Both text writers are
    understood:
      * block_csr_matrix (the open-source Jacobian): '# block_csr_matrix  n_block_rows=..
        block_size=.. n_blocks=..' header, then one line 'block_row block_col : values' per
        non-zero block, values row-major;
      * csr_matrix::export_matrix_to_file_csr: a header line n_rows n_cols n_non_zeros block_size,
        the row pointers, then per non-zero block its column index and values row-major, with
        // comment lines.
    :param filename: path to the .csr file
    :return: scipy BSR matrix with blocks of size block_size
    '''
    with open(filename) as f:
        first = f.readline()
    if first.startswith('# block_csr_matrix'):
        header = dict(item.split('=') for item in first.split() if '=' in item)
        n_rows, b, nnz = (
            int(header[key]) for key in ('n_block_rows', 'block_size', 'n_blocks')
        )
        entries = np.loadtxt(
            filename, comments='#', converters={2: lambda _: 0.0}, ndmin=2
        )
        assert entries.shape == (nnz, 3 + b * b), (
            f'{filename}: unexpected layout {entries.shape}'
        )
        rows = entries[:, 0].astype(np.int64)
        indices = entries[:, 1].astype(np.int64)
        data = entries[:, 3:].reshape(nnz, b, b)
        indptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        indptr = np.cumsum(indptr)
        return bsr_matrix((data, indices, indptr), shape=(n_rows * b, n_rows * b))

    with open(filename) as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith('//')]
    n_rows, n_cols, nnz, b = (int(v) for v in lines[0].split())
    indptr = np.array(lines[1 : n_rows + 2], dtype=np.int64)
    entries = np.loadtxt(lines[n_rows + 2 : n_rows + 2 + nnz], ndmin=2)
    indices = entries[:, 0].astype(np.int64)
    data = entries[:, 1:].reshape(nnz, b, b)
    return bsr_matrix((data, indices, indptr), shape=(n_rows * b, n_cols * b))


def read_vector(filename: str) -> np.ndarray:
    '''
    Read a vector written by the engine (one value per line), e.g. the .rhs and .sol files that
    accompany a .csr dump.
    '''
    return np.loadtxt(filename, ndmin=1)


def plot_bcsr_matrix(mat, filename='mat.png'):
    import matplotlib.pyplot as plt

    plt.spy(mat)
    plt.savefig(filename)
    plt.close()
