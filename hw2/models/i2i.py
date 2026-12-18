import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def top_indices(values, limit):
    indices = np.flatnonzero(values > 0)
    if len(indices) > limit:
        indices = indices[np.argpartition(values[indices], -limit)[-limit:]]
    return indices[np.lexsort((indices, -values[indices]))]


def build_features(history, items, n_users, seed=42, neighbors=30, ppr_k=80, text_k=40, restart=0.5, iterations=25):
    n = len(items)
    positive = history[history.rating.eq(1)]
    matrix = sparse.csr_matrix((np.ones(len(positive), dtype=np.float32), (positive.user, positive.item)), shape=(n_users, n))
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    cooccurrence = (matrix.T @ matrix).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    scale = sparse.diags(1 / np.sqrt(np.maximum(counts, 1)))
    similarity = (scale @ cooccurrence @ scale).tocsr()
    rows, cols, values = [], [], []
    for i in range(n):
        row = similarity.getrow(i).toarray().ravel()
        selected = top_indices(row, neighbors)
        rows.extend([i] * len(selected))
        cols.extend(selected)
        values.extend(row[selected])
    graph = sparse.csr_matrix((values, (rows, cols)), shape=(n, n), dtype=np.float32)
    isolated = np.flatnonzero(np.asarray(graph.sum(axis=1)).ravel() == 0)
    graph = graph + sparse.csr_matrix((np.ones(len(isolated)), (isolated, isolated)), shape=(n, n))
    transition = normalize(graph, norm='l1', axis=1).astype(np.float32)
    word_vectorizer = TfidfVectorizer(max_features=25000, min_df=3, max_df=0.8, sublinear_tf=True, dtype=np.float32)
    words = word_vectorizer.fit_transform(items.text)
    char_vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=40000, min_df=3, sublinear_tf=True, dtype=np.float32)
    chars = char_vectorizer.fit_transform(items.title + ' ' + items.content.str.slice(0, 500))
    latent = normalize(TruncatedSVD(n_components=48, random_state=seed).fit_transform(words))
    exposures = np.bincount(history.item, minlength=n)
    ctr = (counts + 1) / (exposures + 2)
    frames = []
    residuals = []
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        sources = np.arange(start, stop)
        initial = np.zeros((stop - start, n), dtype=np.float32)
        initial[np.arange(stop - start), sources] = 1
        scores = initial.copy()
        for _ in range(iterations):
            updated = restart * initial + (1 - restart) * (transition.T @ scores.T).T
            residual = np.abs(updated - scores).sum(axis=1).max()
            scores = updated
        residuals.append(float(residual))
        lexical = (words[start:stop] @ words.T).toarray()
        character = (chars[start:stop] @ chars.T).toarray()
        semantic = latent[start:stop] @ latent.T
        collaborative = similarity[start:stop].toarray()
        for offset, source in enumerate(sources):
            scores[offset, source] = 0
            lexical[offset, source] = 0
            candidates = np.union1d(top_indices(scores[offset], ppr_k), top_indices(lexical[offset], text_k))
            frames.append(pd.DataFrame({
                'source': source, 'candidate': candidates,
                'ppr': scores[offset, candidates],
                'collaborative': collaborative[offset, candidates],
                'lexical': lexical[offset, candidates],
                'character': character[offset, candidates],
                'latent': semantic[offset, candidates],
                'source_likes': np.log1p(counts[source]),
                'candidate_likes': np.log1p(counts[candidates]),
                'candidate_views': np.log1p(exposures[candidates]),
                'candidate_ctr': ctr[candidates],
            }))
    pairs = pd.concat(frames, ignore_index=True)
    pairs['log_ppr'] = np.log1p(10000 * pairs.ppr)
    info = {'graph_edges': graph.nnz, 'isolated_items': len(isolated), 'max_ppr_residual': max(residuals), 'word_features': words.shape[1], 'char_features': chars.shape[1]}
    return pairs, info
