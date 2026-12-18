import hashlib
import heapq
import json
from collections import Counter

import numpy as np
import pandas as pd


def stable_seed(value, seed=42):
    return int.from_bytes(hashlib.blake2b(f'{seed}:{value}'.encode(), digest_size=8).digest(), 'little')


def parse_ratings(value):
    return json.loads(value.replace("'", '"'))


def load_sample(path, n_users=6000, seed=42):
    selected = []
    item_ids = set()
    counts = Counter()
    ratings = Counter()
    for chunk in pd.read_csv(path, usecols=['userId', 'trainRatings', 'testRatings'], dtype=str, chunksize=5000):
        for uid, train_text, test_text in chunk.itertuples(index=False, name=None):
            train = parse_ratings(train_text)
            item_ids.update(train)
            ratings.update(train.values())
            counts['users'] += 1
            counts['train_interactions'] += len(train)
            counts['test_interactions'] += test_text.count(':')
            if len(train) < 60 or sum(v == 1 for v in train.values()) < 10:
                continue
            counts['eligible_train_users'] += 1
            entry = (-stable_seed(uid, seed), uid, train_text, test_text)
            if len(selected) < n_users:
                heapq.heappush(selected, entry)
            elif entry[0] > selected[0][0]:
                heapq.heapreplace(selected, entry)
    users = []
    for _, uid, train_text, test_text in sorted(selected, reverse=True):
        users.append({'user': uid, 'train': parse_ratings(train_text), 'test_text': test_text})
    counts['train_items'] = len(item_ids)
    counts['train_rating_0'] = ratings[0]
    counts['train_rating_1'] = ratings[1]
    counts['other_train_ratings'] = sum(v for k, v in ratings.items() if k not in (0, 1))
    return users, dict(counts)


def split_users(users, seed=42):
    parts = {'history': [], 'fit': [], 'validation': []}
    for u, user in enumerate(users):
        pairs = sorted(user['train'].items())
        order = np.random.default_rng(stable_seed(user['user'], seed)).permutation(len(pairs))
        first, second = int(len(pairs) * 0.6), int(len(pairs) * 0.8)
        for name, indices in zip(parts, np.split(order, [first, second])):
            parts[name].extend((u, pairs[i][0], pairs[i][1]) for i in indices)
    return {name: pd.DataFrame(rows, columns=['user', 'item', 'rating']) for name, rows in parts.items()}


def load_catalog(path, history, max_items=4000, min_likes=3):
    popularity = history.loc[history.rating.eq(1), 'item'].value_counts()
    eligible = set(popularity[popularity.ge(min_likes)].index)
    frames = []
    total = 0
    for chunk in pd.read_csv(path, usecols=['itemId', 'title', 'content'], dtype=str, chunksize=5000):
        total += len(chunk)
        chunk = chunk[chunk.itemId.isin(eligible)].fillna('')
        frames.append(chunk)
    items = pd.concat(frames, ignore_index=True).drop_duplicates('itemId')
    items = items[(items.title.str.strip().str.len() + items.content.str.strip().str.len()).gt(0)].copy()
    items['likes'] = items.itemId.map(popularity)
    items = items.sort_values(['likes', 'itemId'], ascending=[False, True]).head(max_items).reset_index(drop=True)
    items['text'] = items.title + ' ' + items.title + ' ' + items.content.str.slice(0, 1500)
    return items, total


def encode_parts(parts, items):
    mapping = dict(zip(items.itemId, items.index))
    result = {}
    for name, frame in parts.items():
        frame = frame[frame.item.isin(mapping)].copy()
        frame['item'] = frame.item.map(mapping).astype(int)
        result[name] = frame.reset_index(drop=True)
    return result


def user_sets(frame, n_users, positive=False):
    result = [set() for _ in range(n_users)]
    if positive:
        frame = frame[frame.rating.eq(1)]
    for u, item in frame[['user', 'item']].itertuples(index=False, name=None):
        result[u].add(item)
    return result
