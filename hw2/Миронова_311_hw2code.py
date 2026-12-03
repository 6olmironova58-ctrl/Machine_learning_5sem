import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    idx = np.argsort(feature_vector)
    feature_sorted = feature_vector[idx]
    target_sorted = target_vector[idx]
    diff_mask = np.diff(feature_sorted) > 0
    thresholds = (feature_sorted[:-1][diff_mask] + feature_sorted[1:][diff_mask]) / 2
    
    if len(thresholds) == 0:
        return np.array([]), np.array([]), None, None

    cumsum_ones = np.cumsum(target_sorted)
    
    threshold_indices = np.where(diff_mask)[0]
    
    n_left = threshold_indices + 1
    sum_left = cumsum_ones[threshold_indices]
    
    total_n = len(target_sorted)
    total_ones = cumsum_ones[-1]
    
    n_right = total_n - n_left
    sum_right = total_ones - sum_left

    p1_left = sum_left / n_left
    p0_left = 1 - p1_left
    H_left = 1 - p1_left**2 - p0_left**2
    
    p1_right = sum_right / n_right
    p0_right = 1 - p1_right
    H_right = 1 - p1_right**2 - p0_right**2
    
    # Критерий Джини Q(R)
    gini_values = -(n_left / total_n) * H_left - (n_right / total_n) * H_right
    
    # Находим лучший порог (максимум Q)
    best_idx = np.argmax(gini_values)
    threshold_best = thresholds[best_idx]
    gini_best = gini_values[best_idx]
    
    return thresholds, gini_values, threshold_best, gini_best


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node):
        # Терминальный узел, если всё одного класса
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        # Нумерация идет от 0
        for feature in range(0, sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    # Зaпрещаем деление на ноль
                    ratio[key] = current_click / current_count if current_count > 0 else 0
                # Упорядочиваем категории по возрастанию доли класса 1
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                # Нужен list для map
                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError
 
            # Проверка на константный признак
            if len(np.unique(feature_vector)) <= 1:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                # Был непривильный регистр у "сategorical"
                elif feature_type == "categorical": 
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            # Вместо списка кортежей берем самый частый класс
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"])
        # Необходим np.logical_not чтобы брать признаки и таргеты из правого поддерева
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"])

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:
        if node['type'] == 'terminal':
            return node['class']
        
        feature = node["feature_split"]
    
        if self._feature_types[feature] == 'real':
            if x[feature] < node['threshold']:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])     
        elif self._feature_types[feature] == 'categorical':
            if x[feature] in node['categories_split']:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])  
        else:
            raise ValueError('Unknown feature type')

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in np.asarray(X):
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
    
    def get_params(self, deep=True):
        return {"feature_types": self._feature_types, "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split, "min_samples_leaf": self._min_samples_leaf}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, "_" + key, value)
        return self
