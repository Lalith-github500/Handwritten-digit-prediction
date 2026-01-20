from PIL import Image,ImageOps
import random
import math

# Helper functions
def softmax(z):
    exps = [math.exp(v) for v in z]
    s = sum(exps)
    return [v / s for v in exps]

def argmax(lst):
    m = lst[0]
    idx = 0
    for i in range(1, len(lst)):
        if lst[i] > m:
            m = lst[i]
            idx = i
    return idx
# Load MNIST from CSV
def load_mnist_csv(path, limit=None):
    data = []
    with open(path, "r") as f:
        lines = f.readlines()[1:]
        if limit:
            lines = lines[:limit]

        for line in lines:
            parts = line.strip().split(",")
            label = int(parts[0])
            pixels = [int(p) / 255.0 for p in parts[1:]]
            data.append((pixels, label))
    return data

train_data = load_mnist_csv("mnist_train.csv", limit=2000)
test_data  = load_mnist_csv("mnist_test.csv",  limit=200)

INPUT = 784
OUTPUT = 10
LR = 0.05

# Initialize weights

weights = [[random.uniform(-0.01, 0.01) for _ in range(INPUT)] for _ in range(OUTPUT)]
bias = [0.0 for _ in range(OUTPUT)]

# Training

for epoch in range(10):
    random.shuffle(train_data)
    for x, y in train_data:
        z = []
        for c in range(OUTPUT):
            s = bias[c]
            for i in range(INPUT):
                s += weights[c][i] * x[i]
            z.append(s)

        probs = softmax(z)

        for c in range(OUTPUT):
            target = 1 if c == y else 0
            error = target - probs[c]

            for i in range(INPUT):
                weights[c][i] += LR * error * x[i]

            bias[c] += LR * error

    print("Epoch", epoch + 1, "completed")
# Test accuracy

correct = 0
for x, y in test_data:
    z = []
    for c in range(OUTPUT):
        s = bias[c]
        for i in range(INPUT):
            s += weights[c][i] * x[i]
        z.append(s)

    pred = argmax(softmax(z))
    if pred == y:
        correct += 1

print("Accuracy:", correct / len(test_data))

# Predict your own image

img = Image.open("image.png").convert("L")   # convert to grayscale
img = ImageOps.invert(img)                   # make background black, digit white
img = img.resize((28, 28))                   # resize to MNIST size

# Convert image to pixel vector (same format as MNIST)
pixels = list(img.getdata())
pixels = [p / 255.0 for p in pixels]         # normalize to 0–1

# Run through the trained model
z = []
for c in range(OUTPUT):
    s = bias[c]
    for i in range(INPUT):
        s += weights[c][i] * pixels[i]
    z.append(s)

print("Predicted Digit:", argmax(softmax(z)))
