import pandas as pd
import re
from collections import Counter, defaultdict
from rutermextract import TermExtractor
import pymorphy3
import multiprocessing as mp
import nltk
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

# Загрузка базовых стоп-слов для фильтрации шума
nltk.download('stopwords', quiet=True)
base_stopwords = set(stopwords.words('russian')) | set(stopwords.words('english'))

# Инициализация (глобальные объекты для процессов)
term_extractor = TermExtractor()  # ← конструктор без параметров
morph = pymorphy3.MorphAnalyzer()

def robust_lemmatize(word):
    """
    Универсальная лемматизация через pymorphy3.
    pymorphy3 корректно обрабатывает:
      - русские слова → точная лемматизация
      - английские слова → возвращает оригинальную форму или лучшую гипотезу
      - смешанные формы (C++, BERT) → возвращает как есть в нижнем регистре
    """
    if not word or len(word.strip('0123456789')) < 2:
        return None

    lower_word = word.lower().strip()
    if lower_word in base_stopwords or len(lower_word) < 2:
        return None

    try:
        parses = morph.parse(word)
        if parses:
            return parses[0].normal_form
    except:
        pass

    return lower_word

def tokenize_preserve_compounds(text):
    """
    Токенизация с сохранением составных форм:
    - Разрешаем внутреннюю пунктуацию: -, +, /, ., _, :
    - Примеры: C++, state-of-the-art, BERT-based, Python3.11, Wi-Fi
    """
    pattern = r'\b(?:[a-zA-Zа-яёЁА-Я0-9]+(?:[-+/.:_][a-zA-Zа-яёЁА-Я0-9]+)*)+\b'
    return re.findall(pattern, text)

def process_document(text):
    """
    Обработка одного документа:
    - Извлечение терминов с параметрами strings=True, nested=True при вызове
    - Лемматизация всех компонентов через pymorphy3
    """
    if not isinstance(text, str) or not text.strip():
        return [], []

    try:
        # ← Ключевое исправление: параметры при вызове, а не в конструкторе
        raw_terms = term_extractor(text, strings=True, nested=True)

        component_lemmas = []
        original_terms = []

        for term_str in raw_terms:
            term_norm = term_str.strip().lower()
            if not term_norm:
                continue

            original_terms.append(term_norm)

            # Разбиваем термин на компоненты и лемматизируем каждый
            components = tokenize_preserve_compounds(term_norm)
            for comp in components:
                lemma = robust_lemmatize(comp)
                if lemma:
                    component_lemmas.append(lemma)

        return component_lemmas, original_terms

    except Exception:
        return [], []

def parallel_process(texts, n_workers=None):
    """
    Параллельная обработка документов через multiprocessing.
    """
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    print(f"🔄 Запуск обработки {len(texts)} документов на {n_workers} ядрах...")

    with mp.Pool(n_workers) as pool:
        results = pool.map(process_document, texts)

    # Агрегация результатов
    all_components = []
    all_terms = []

    for comp_lemmas, terms in results:
        all_components.extend(comp_lemmas)
        all_terms.extend(terms)

    print(f"✅ Обработано {len(texts)} документов")
    print(f"   Извлечено {len(all_terms)} терминов (включая подтермины)")
    print(f"   Получено {len(all_components)} компонентов для анализа\n")

    return all_components, all_terms

# === Основной пайплайн ===
def build_stopword_candidates():
    # Загрузка данных
    df = pd.read_csv('data/math/train.csv')
    text_column = 'abstract' if 'abstract' in df.columns else df.columns[0]
    texts = df[text_column].dropna().astype(str).tolist()

    print(f"📊 Загружено {len(texts)} документов из колонки '{text_column}'\n")

    # Параллельная обработка
    all_components, all_terms = parallel_process(texts)

    if not all_components:
        print("❌ Не найдено компонентов для анализа. Проверьте данные.")
        return None, []

    # Статистика по компонентам
    component_counter = Counter(all_components)
    total_components = len(all_components)

    # Документная частота (на подвыборке 1000 документов для скорости)
    print("📈 Подсчёт документной частоты (анализ 1000 документов)...")
    sample_size = min(1000, len(texts))
    doc_freq = defaultdict(set)

    for idx in range(sample_size):
        lemmas, _ = process_document(texts[idx])
        for lemma in set(lemmas):
            doc_freq[lemma].add(idx)

    # Формирование кандидатов на стоп-слова
    candidates = []
    generic_terms = {
        # Русские обобщённые термины
        'метод', 'подход', 'анализ', 'результат', 'исследование', 'модель',
        'система', 'процесс', 'проблема', 'задача', 'цель', 'алгоритм',
        'параметр', 'значение', 'условие', 'фактор', 'этап', 'основа',
        'степень', 'уровень', 'вид', 'тип', 'форма', 'способ', 'средство',
        'пример', 'случай', 'часть', 'область', 'структура', 'свойство',
        # Английские аналоги
        'method', 'approach', 'analysis', 'result', 'study', 'research',
        'model', 'system', 'process', 'problem', 'task', 'goal', 'algorithm',
        'parameter', 'value', 'condition', 'factor', 'stage', 'basis',
        'degree', 'level', 'type', 'form', 'way', 'means', 'example', 'case',
        'part', 'field', 'structure', 'property'
    }

    median_freq = component_counter.most_common()[len(component_counter)//2][1] if component_counter else 1

    for component, freq in component_counter.most_common():
        doc_ratio = len(doc_freq.get(component, set())) / sample_size
        rel_freq = freq / total_components

        reasons = []

        # Эвристика 1: очень высокая документная частота (>75%)
        if doc_ratio > 0.75:
            reasons.append('very_high_doc_freq')

        # Эвристика 2: обобщённые термины с умеренной частотой
        if component in generic_terms and freq > 50:
            reasons.append('generic_scientific')

        # Эвристика 3: высокая относительная частота (>0.5%)
        if rel_freq > 0.005:
            reasons.append('high_relative_freq')

        # Эвристика 4: частота значительно выше медианы
        if freq > median_freq * 10:
            reasons.append('extreme_outlier')

        if reasons:
            candidates.append({
                'component': component,
                'absolute_freq': freq,
                'relative_freq': f"{rel_freq:.2%}",
                'doc_coverage': f"{doc_ratio:.1%}",
                'reasons': ', '.join(reasons)
            })

    # Формирование и сохранение датафрейма
    candidates_df = pd.DataFrame(candidates)
    candidates_df = candidates_df.drop_duplicates('component')
    candidates_df = candidates_df.sort_values('absolute_freq', ascending=False)

    output_file = 'stopword_candidates.csv'
    candidates_df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"✅ Найдено {len(candidates_df)} кандидатов на стоп-слова")
    print(f"📁 Сохранено в: {output_file}\n")

    # Вывод топ-50 кандидатов
    print("=" * 90)
    print("ТОП-50 КАНДИДАТОВ НА СТОП-СЛОВА")
    print("=" * 90)
    display_cols = ['component', 'absolute_freq', 'relative_freq', 'doc_coverage', 'reasons']
    print(candidates_df.head(50)[display_cols].to_string(index=False))

    # Примеры терминов с проблемными компонентами
    print("\n" + "=" * 90)
    print("ПРИМЕРЫ ТЕРМИНОВ С ТОП-15 ПРОБЛЕМНЫМИ КОМПОНЕНТАМИ")
    print("=" * 90)

    top_components = set(candidates_df.head(15)['component'])
    term_examples = defaultdict(list)

    for term in all_terms[:3000]:
        comps = tokenize_preserve_compounds(term)
        for comp in comps:
            lemma = robust_lemmatize(comp)
            if lemma in top_components and len(term_examples[lemma]) < 2:
                term_examples[lemma].append(term)

    for comp in sorted(top_components, key=lambda x: candidates_df[candidates_df['component'] == x]['absolute_freq'].values[0], reverse=True)[:15]:
        if term_examples.get(comp):
            print(f"\n🔹 '{comp}':")
            for ex in term_examples[comp]:
                print(f"   → {ex}")

    return candidates_df, all_terms

# Запуск пайплайна
if __name__ == '__main__':
    candidates_df, all_terms = build_stopword_candidates()
