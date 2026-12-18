import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import stable_seed


RELEVANCE_FEATURES = ['log_ppr', 'collaborative', 'character', 'latent']
ATTRACTION_FEATURES = RELEVANCE_FEATURES + ['lexical', 'relevance', 'source_likes', 'candidate_likes', 'candidate_views', 'candidate_ctr']


def fit_relevance(pairs, seed=42, lexical_threshold=0.12):
    pairs = pairs.copy()
    pairs['label'] = pairs.lexical.ge(lexical_threshold).astype(int)
    pairs['split'] = [stable_seed(f'{min(a, b)}:{max(a, b)}', seed) % 10 for a, b in zip(pairs.source, pairs.candidate)]
    train = pairs[pairs.split.lt(6)].sample(n=min(120000, pairs.split.lt(6).sum()), random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(train[RELEVANCE_FEATURES], train.label)
    pairs['relevance'] = model.predict_proba(pairs[RELEVANCE_FEATURES])[:, 1]
    return model, pairs


def make_examples(pairs, anchors, ratings):
    lists = {int(source): frame for source, frame in pairs[pairs.keep].groupby('source')}
    observations = {int(u): dict(zip(frame.item, frame.rating)) for u, frame in ratings.groupby('user')}
    rows = []
    for user, sources in enumerate(anchors):
        rated = observations.get(user, {})
        for source in sorted(sources):
            if source not in lists:
                continue
            frame = lists[source]
            for index, candidate in zip(frame.index, frame.candidate):
                if candidate in rated:
                    rows.append((user, source, int(candidate), index, rated[candidate]))
    examples = pd.DataFrame(rows, columns=['user', 'source', 'candidate', 'pair', 'rating'])
    examples['weight'] = 1 / examples.groupby(['user', 'candidate'])['source'].transform('size')
    return examples


def fit_attraction(pairs, examples, leaves=15, seed=42):
    model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=leaves, learning_rate=0.08, min_samples_leaf=40, l2_regularization=2, early_stopping=False, random_state=seed)
    model.fit(pairs.loc[examples.pair, ATTRACTION_FEATURES], examples.rating, sample_weight=examples.weight)
    return model


def group_ndcg(examples, scores, k=10):
    frame = examples.copy()
    frame['score'] = scores
    frame = frame.sort_values(['user', 'source', 'score', 'candidate'], ascending=[True, True, False, True])
    values = []
    for _, group in frame.groupby(['user', 'source'], sort=False):
        positives = int(group.rating.eq(1).sum())
        if positives == 0:
            continue
        gains = group.rating.eq(1).to_numpy()[:k]
        dcg = (gains / np.log2(np.arange(len(gains)) + 2)).sum()
        ideal = (1 / np.log2(np.arange(min(k, positives)) + 2)).sum()
        values.append(dcg / ideal)
    return float(np.mean(values)), len(values)


def recommend(pairs, anchors, seen, candidate_score='relevance', ranking_score='relevance', limit=200, k=10):
    lists = {int(source): (frame.candidate.to_numpy(), frame[candidate_score].to_numpy(), frame[ranking_score].to_numpy()) for source, frame in pairs.groupby('source')}
    recommendations, pools = [], []
    for sources, excluded in zip(anchors, seen):
        chunks = [lists[source] for source in sorted(sources) if source in lists]
        if not chunks:
            recommendations.append([])
            pools.append([])
            continue
        candidates, retrieval, ranking = (np.concatenate([chunk[i] for chunk in chunks]) for i in range(3))
        mask = ~np.isin(candidates, list(excluded))
        candidates, retrieval, ranking = candidates[mask], retrieval[mask], ranking[mask]
        unique, inverse = np.unique(candidates, return_inverse=True)
        pool_scores = np.full(len(unique), -np.inf)
        rank_scores = np.full(len(unique), -np.inf)
        np.maximum.at(pool_scores, inverse, retrieval)
        np.maximum.at(rank_scores, inverse, ranking)
        selected = np.lexsort((unique, -pool_scores))[:limit]
        pool = unique[selected].tolist()
        order = np.lexsort((unique[selected], -rank_scores[selected]))[:k]
        top = unique[selected[order]].tolist()
        pools.append(pool)
        recommendations.append(top)
    return recommendations, pools


def evaluate(recommendations, targets, users, k=10):
    values = []
    for user in users:
        relevant = targets[user]
        recommended = recommendations[user][:k]
        hits = np.array([item in relevant for item in recommended])
        recall = float(hits.sum() / len(relevant))
        dcg = float((hits / np.log2(np.arange(len(hits)) + 2)).sum())
        ideal = float((1 / np.log2(np.arange(min(k, len(relevant))) + 2)).sum())
        values.append((dcg / ideal, recall))
    return pd.DataFrame(values, index=users, columns=[f'NDCG@{k}', f'Recall@{k}'])
