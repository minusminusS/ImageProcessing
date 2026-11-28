import numpy as np
import cv2
import matplotlib.pyplot as plt
import zipfile
from collections import defaultdict
from pathlib import Path
import os


def save_fig(name):
    plt.savefig(os.path.join('../Data', name), dpi=300, bbox_inches='tight')


photo = cv2.imread('photo.png')

photo_rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
archive = next(Path('07_image_date_in_data_analysis').glob('data.zip'))
symbols = list('0123456789+-htwy')
rng = np.random.default_rng(42)

# 1. Данные и подготовка изображений символов


def prepare_symbol(img):
    _, binary = cv2.threshold(img, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return np.zeros((32, 32), dtype=np.uint8)
    crop = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 26 / max(h, w)
    resized = cv2.resize(crop, (max(1, round(w * scale)),
                                 max(1, round(h * scale))))
    result = np.zeros((32, 32), dtype=np.uint8)
    y = (32 - resized.shape[0]) // 2
    x = (32 - resized.shape[1]) // 2
    result[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return result


def vectorize(img):
    # Гистограммы направлений градиента
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.floor((angle % 180) / 20).astype(np.int32)
    result = []
    for y in range(0, 32, 8):
        for x in range(0, 32, 8):
            hist = np.bincount(bins[y:y+8, x:x+8].ravel(),
                               weights=magnitude[y:y+8, x:x+8].ravel(),
                               minlength=9)
            result.extend(hist / (np.linalg.norm(hist) + 1e-8))
    return np.asarray(result, dtype=np.float32)


# сбалансированная выборка
images = defaultdict(list)
with zipfile.ZipFile(archive) as data:
    for name in data.namelist():
        parts = name.split('/')
        if (len(parts) == 2 and parts[0] in symbols
                and parts[1].lower().endswith(('.jpg', '.png'))):
            images[parts[0]].append(name)

    X_train, y_train, X_valid, y_valid, X_test, y_test = [], [], [], [], [], []
    samples = defaultdict(list)
    for symbol in symbols:
        names = rng.choice(sorted(images[symbol]), size=500, replace=False)
        for i, name in enumerate(names):
            raw = np.frombuffer(data.read(str(name)), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            prepared = prepare_symbol(img)
            if i < 400:
                X_train.append(vectorize(prepared))
                y_train.append(symbol)
            elif i < 450:
                X_valid.append(vectorize(prepared))
                y_valid.append(symbol)
            else:
                X_test.append(vectorize(prepared))
                y_test.append(symbol)
                samples[symbol].append(img)

X_train = np.asarray(X_train, dtype=np.float32)
X_valid = np.asarray(X_valid, dtype=np.float32)
X_valid = np.asarray(X_valid, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)
y_train = np.asarray(y_train)
y_valid = np.asarray(y_valid)
y_valid = np.asarray(y_valid)
y_test = np.asarray(y_test)
print('Обучение:', len(X_train), '\nПроверка:', len(X_valid), '\nТест:', len(X_test),
      '\nКлассов:', len(symbols))


# 2. Метод k ближайших соседей и выбор k


def knn_predict(data, k):
    # расстояния Евклида
    distances = np.maximum(0, (data * data).sum(axis=1, keepdims=True)
                           + (X_train * X_train).sum(axis=1)[None, :]
                           - 2 * data @ X_train.T)
    nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
    result = []
    for row, ids in enumerate(nearest):
        counts = np.bincount([symbols.index(y_train[i]) for i in ids],
                             minlength=len(symbols))
        candidates = np.flatnonzero(counts == counts.max())
        best = min(candidates, key=lambda label:
                   distances[row, ids[y_train[ids] == symbols[label]]].mean())
        result.append(symbols[best])
    return np.asarray(result)


accuracy = {}
for k in (1, 3, 5, 7, 9):
    predicted = knn_predict(X_valid, k)
    accuracy[k] = np.mean(predicted == y_valid)
    print(f'k = {k}: accuracy = {accuracy[k]:.3f}')

best_k = max(accuracy, key=accuracy.get)
print('Лучший k:', best_k)
test_predicted = knn_predict(X_test, best_k)
test_accuracy = np.mean(test_predicted == y_test)
print(f'Accuracy на отдельном тесте: {test_accuracy:.3f}')

plt.figure(figsize=(6, 3))
plt.plot(list(accuracy), list(accuracy.values()), marker='o')
plt.xlabel('Число соседей k')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.tight_layout()
save_fig('L7_knn_accuracy.png')
plt.show()


# 3. Генерация строк из допустимых рукописных символов


def generate_sequences(count=3, texts=None):
    if texts is None:
        texts = []
        for _ in range(count):
            words = []
            for _ in range(int(rng.integers(2, 4))):
                word = ''.join(rng.choice(symbols, size=int(rng.integers(2, 5))))
                words.append(word)
            texts.append(' '.join(words))

    result = []
    for text in texts:
        glyphs = [None if ch == ' ' else
                  samples[ch][int(rng.integers(len(samples[ch])))]
                  for ch in text]
        result.append((text, glyphs))
    return result


def draw_sequence(text, glyphs):
    width = 40 + 60 * sum(ch != ' ' for ch in text) + 27 * text.count(' ')
    canvas = np.full((90, width), 255, dtype=np.uint8)
    x = 18
    for ch, glyph in zip(text, glyphs):
        if ch == ' ':
            x += 27
            continue
        canvas[20:65, x:x + 45][glyph < 180] = 0
        x += 60
    return canvas


sequences = generate_sequences(3)
for text, glyphs in sequences:
    print('Строка:', text, '| символов:', sum(g is not None for g in glyphs),
          '| пробелов:', sum(g is None for g in glyphs))

generated_text, generated_glyphs = sequences[0]
generated_image = draw_sequence(generated_text, generated_glyphs)
plt.figure(figsize=(11, 2))
plt.imshow(generated_image, cmap='gray')
plt.title(f'Сгенерировано: {generated_text}')
plt.axis('off')
plt.tight_layout()
save_fig('L7_generated_sequence.png')
plt.show()


# 4. Выделение символов и распознавание сгенерированной строки

def find_boxes(gray):
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thick = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(thick, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(contour) for contour in contours
             if cv2.contourArea(contour) > 15]
    return sorted(boxes, key=lambda box: box[0])


def recognize(gray, boxes, word_gap=None, letter_digit_space=False):
    vectors = []
    for x, y, w, h in boxes:
        crop = gray[max(y-3, 0):min(y+h+3, gray.shape[0]),
                    max(x-3, 0):min(x+w+3, gray.shape[1])]
        vectors.append(vectorize(prepare_symbol(crop)))

    predicted = knn_predict(np.asarray(vectors, dtype=np.float32), best_k)
    result = ''
    for i, ch in enumerate(predicted):
        if (word_gap is not None and i > 0 and
            (boxes[i][0] + boxes[i][2] / 2) -
            (boxes[i-1][0] + boxes[i-1][2] / 2) > word_gap):
            result += ' '
        if letter_digit_space and i > 0 and predicted[i-1].isalpha() and ch.isdigit():
            result += ' '
        result += ch
    return result


generated_boxes = find_boxes(generated_image)
generated_result = recognize(generated_image, generated_boxes, word_gap=82)
print('Исходная строка:   ', generated_text)
print('После распознавания:', generated_result)


# 5. Распознавание photo.png



photo_gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
photo_boxes = find_boxes(photo_gray)
photo_result = recognize(photo_gray, photo_boxes, letter_digit_space=True)
print('Набор:', ''.join(symbols))
print('Распознано на фото', photo_result)

marked = photo_rgb.copy()
for x, y, w, h in photo_boxes:
    cv2.rectangle(marked, (x, y), (x+w, y+h), (255, 30, 30), 2)

plt.figure(figsize=(14, 6))
plt.subplot(2, 1, 1)
plt.imshow(photo_rgb)
plt.title('Исходная фотография')
plt.axis('off')

plt.subplot(2, 1, 2)
plt.imshow(marked)
plt.title(f'Выделенные символы: {photo_result}')
plt.axis('off')
plt.tight_layout()
save_fig('L7_photo_recognition.png')
plt.show()