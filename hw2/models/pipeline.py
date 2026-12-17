import numpy as np
import torch
import torch.nn.functional as F

from catboost import CatBoostClassifier


def train_lightgcn(
    n_users,
    n_items,
    positive_pairs,
    dimension=48,
    layers=2,
    epochs=20,
    seed=42,
    device="cpu",
):
    rng = np.random.default_rng(seed)

    edge_users = np.array(
        [pair[0] for pair in positive_pairs],
        dtype=np.int64,
    )
    edge_items = np.array(
        [pair[1] for pair in positive_pairs],
        dtype=np.int64,
    )

    source = np.concatenate([
        edge_users,
        edge_items + n_users,
    ])

    target = np.concatenate([
        edge_items + n_users,
        edge_users,
    ])

    degree = np.bincount(
        source,
        minlength=n_users + n_items,
    ).astype(np.float32)

    weights = 1.0 / np.sqrt(
        np.maximum(degree[source], 1)
        * np.maximum(degree[target], 1)
    )

    adjacency = torch.sparse_coo_tensor(
        torch.tensor(
            np.vstack([source, target]),
            dtype=torch.long,
            device=device,
        ),
        torch.tensor(
            weights,
            dtype=torch.float32,
            device=device,
        ),
        (n_users + n_items, n_users + n_items),
    ).coalesce()

    user_embedding = torch.nn.Embedding(
        n_users,
        dimension,
    ).to(device)

    item_embedding = torch.nn.Embedding(
        n_items,
        dimension,
    ).to(device)

    torch.nn.init.normal_(user_embedding.weight, std=0.1)
    torch.nn.init.normal_(item_embedding.weight, std=0.1)

    optimizer = torch.optim.Adam(
        list(user_embedding.parameters())
        + list(item_embedding.parameters()),
        lr=0.01,
    )

    positives_by_user = [set() for _ in range(n_users)]

    for user, item in positive_pairs:
        positives_by_user[user].add(item)

    def propagate():
        current = torch.cat(
            [user_embedding.weight, item_embedding.weight],
            dim=0,
        )

        representations = [current]

        for _ in range(layers):
            current = torch.sparse.mm(adjacency, current)
            representations.append(current)

        result = torch.stack(representations).mean(dim=0)

        return result[:n_users], result[n_users:]

    for epoch in range(epochs):
        batch_size = min(len(positive_pairs), 60_000)

        indices = rng.choice(
            len(positive_pairs),
            size=batch_size,
            replace=False,
        )

        batch_users = edge_users[indices]
        batch_positive = edge_items[indices]
        batch_negative = rng.integers(
            0,
            n_items,
            size=batch_size,
        )

        for i, user in enumerate(batch_users):
            while batch_negative[i] in positives_by_user[user]:
                batch_negative[i] = rng.integers(0, n_items)

        u = torch.tensor(batch_users, device=device)
        p = torch.tensor(batch_positive, device=device)
        n = torch.tensor(batch_negative, device=device)

        optimizer.zero_grad()

        user_vectors, item_vectors = propagate()

        positive_scores = (
            user_vectors[u] * item_vectors[p]
        ).sum(dim=1)

        negative_scores = (
            user_vectors[u] * item_vectors[n]
        ).sum(dim=1)

        bpr = -F.logsigmoid(
            positive_scores - negative_scores
        ).mean()

        regularization = 1e-4 * (
            user_embedding(u).pow(2).mean()
            + item_embedding(p).pow(2).mean()
            + item_embedding(n).pow(2).mean()
        )

        loss = bpr + regularization
        loss.backward()
        optimizer.step()

        print(f"Эпоха {epoch + 1:02d}: loss = {loss.item():.4f}")

    with torch.no_grad():
        _, item_vectors = propagate()
        item_vectors = F.normalize(item_vectors, dim=1)

    return item_vectors.cpu().numpy()


def pair_features(
    source,
    candidate,
    graph_vectors,
    text_vectors,
    tfidf_matrix,
    popularity,
):
    source = np.asarray(source, dtype=np.int64)
    candidate = np.asarray(candidate, dtype=np.int64)

    graph_similarity = np.sum(
        graph_vectors[source] * graph_vectors[candidate],
        axis=1,
    )

    semantic_similarity = np.sum(
        text_vectors[source] * text_vectors[candidate],
        axis=1,
    )

    lexical_similarity = np.asarray(
        tfidf_matrix[source]
        .multiply(tfidf_matrix[candidate])
        .sum(axis=1)
    ).ravel()

    return np.column_stack([
        graph_similarity,
        lexical_similarity,
        semantic_similarity,
        np.log1p(popularity[source]),
        np.log1p(popularity[candidate]),
    ]).astype(np.float32)


def train_classifier(X, y, seed=42, iterations=300, depth=5):
    if len(y) < 30 or len(np.unique(y)) < 2:
        raise ValueError(
            "Недостаточно примеров двух классов для обучения модели."
        )

    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.06,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=4,
        verbose=False,
    )

    model.fit(X, y)
    return model


def binary_ranking_metrics(recommendations, targets, k=10):
    hits = np.array(
        [int(item in targets) for item in recommendations[:k]],
        dtype=np.float64,
    )

    recall = hits.sum() / len(targets)

    discounts = 1 / np.log2(np.arange(2, len(hits) + 2))
    dcg = np.sum(hits * discounts)

    ideal_length = min(k, len(targets))
    ideal_discounts = 1 / np.log2(
        np.arange(2, ideal_length + 2)
    )

    ndcg = dcg / ideal_discounts.sum()

    return float(recall), float(ndcg)

_pair_features_original = pair_features

def pair_features(
    source,
    candidate,
    graph_vectors,
    text_vectors,
    tfidf_matrix,
    popularity,
):
    source = np.asarray(source, dtype=np.int64)
    candidate = np.asarray(candidate, dtype=np.int64)

    result = np.empty((len(source), 5), dtype=np.float32)
    batch_size = 10_000

    for start in range(0, len(source), batch_size):
        end = min(start + batch_size, len(source))

        result[start:end] = _pair_features_original(
            source[start:end],
            candidate[start:end],
            graph_vectors,
            text_vectors,
            tfidf_matrix,
            popularity,
        )

    return result
def build_i2i_pairs(graph_vectors, tfidf_matrix, graph_k, text_k):
    """Объединяет ближайших соседей по графу и тексту."""
    from sklearn.neighbors import NearestNeighbors

    n_items = len(graph_vectors)

    graph_knn = NearestNeighbors(
        n_neighbors=min(graph_k + 1, n_items),
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    graph_knn.fit(graph_vectors)
    graph_neighbors = graph_knn.kneighbors(
        graph_vectors,
        return_distance=False,
    )

    text_knn = NearestNeighbors(
        n_neighbors=min(text_k + 1, n_items),
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    text_knn.fit(tfidf_matrix)
    text_neighbors = text_knn.kneighbors(
        tfidf_matrix,
        return_distance=False,
    )

    pairs = set()

    for source in range(n_items):
        for candidate in graph_neighbors[source]:
            if source != candidate:
                pairs.add((source, int(candidate)))

        for candidate in text_neighbors[source]:
            if source != candidate:
                pairs.add((source, int(candidate)))

    pairs = sorted(pairs)

    source = np.array(
        [pair[0] for pair in pairs],
        dtype=np.int64,
    )
    candidate = np.array(
        [pair[1] for pair in pairs],
        dtype=np.int64,
    )

    return source, candidate


def fit_relevance_model(edge_features, source_train_mask, seed=42):
    """Обучает модель воспроизводить автоматическую разметку."""
    teacher_score = (
        0.4 * edge_features[:, 1]
        + 0.6 * edge_features[:, 2]
    )

    threshold = np.quantile(
        teacher_score[source_train_mask],
        0.60,
    )

    labels = (teacher_score >= threshold).astype(int)

    model = train_classifier(
        edge_features[source_train_mask],
        labels[source_train_mask],
        seed=seed,
    )

    scores = model.predict_proba(edge_features)[:, 1]

    return model, labels, scores


def fit_attractiveness_model(
    features,
    labels,
    relevance_model,
    relevance_threshold,
    seed=42,
):
    """Обучает модель реакции на парах после фильтра релевантности."""
    relevance = relevance_model.predict_proba(features)[:, 1]
    mask = relevance >= relevance_threshold

    model_features = np.column_stack([features, relevance])

    model = train_classifier(
        model_features[mask],
        labels[mask],
        seed=seed,
    )

    return model, relevance, mask


def rank_candidates(group, score_column, k=10):
    """Возвращает идентификаторы кандидатов по убыванию оценки."""
    return (
        group.sort_values(score_column, ascending=False)["candidate"]
        .head(k)
        .tolist()
    )
