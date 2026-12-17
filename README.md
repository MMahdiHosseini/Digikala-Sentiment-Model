<div dir="rtl">

# 🛒 تحلیل احساسات نظرات دیجی‌کالا با TensorFlow

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Task-Text%20Classification-8A2BE2)
![Language](https://img.shields.io/badge/Language-Persian-009688)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-69.9%25-brightgreen)

> یک مدل سبک و سریع برای پیش‌بینی **وضعیت پیشنهاد خرید** (توصیه می‌کنم / توصیه نمی‌کنم / نظری ندارم) از روی متن فارسی نظرات کاربران دیجی‌کالا.

---

## 📥 دانلود مدل

<div align="center">

### 👉 [**دانلود مدل آموزش‌دیده (`model.keras`)**](https://drive.usercontent.google.com/download?id=1iR7hNOBcciABkGmfc21aGy3T02mXZ_CO&export=download&authuser=1) 👈

</div>

---

## ✨ خلاصه پروژه

| مورد | توضیح |
|---|---|
| **هدف** | طبقه‌بندی ۳ کلاسه‌ی نظرات فارسی |
| **دیتاست** | [Digikala Comments & Products](https://www.kaggle.com/datasets/radeai/digikala-comments-and-products) (Kaggle) |
| **حجم خام** | ≈ ۶.۱۶ میلیون نظر |
| **ورودی مدل** | متن خام (بدون نیاز به پیش‌پردازش بیرونی) |
| **خروجی مدل** | احتمال هر یک از ۳ کلاس |
| **فریم‌ورک** | TensorFlow / Keras |

## 🏷️ کلاس‌ها

| برچسب | معنی |
|:---:|---|
| `0` | `no_idea` — نظری ندارم |
| `1` | `not_recommended` — توصیه نمی‌کنم |
| `2` | `recommended` — توصیه می‌کنم |

---

## 🧹 پیش‌پردازش داده

1. نگه‌داشتن ستون‌های `body` ، `rate` و `recommendation_status`
2. حذف ردیف‌های خالی (≈ ۳.۸ میلیون ردیف باقی می‌ماند)
3. کدگذاری برچسب‌ها با `LabelEncoder`
4. حذف نظرات تکراری در کلاس *recommended*
5. **متوازن‌سازی:** کلاس *recommended* بسیار غالب بود و فقط **۲۰٪** آن نگه داشته شد
6. تقسیم **طبقه‌ای (stratified)** داده‌ها:

| مجموعه | سهم |
|---|:---:|
| Train | ۸۵٪ |
| Validation | ۷.۵٪ |
| Test | ۷.۵٪ |

**پاک‌سازی متن** (داخل خود مدل، با `clean_text`): تبدیل به حروف کوچک ← حذف تگ‌های HTML ← حذف علائم نگارشی ← نرمال‌سازی فاصله‌ها.

---

## 🧠 معماری مدل

```
متن خام → TextVectorization → Embedding → GlobalAveragePooling1D → Dense(32, ReLU) → Dense(3, Softmax)
```

| لایه | خروجی | پارامتر |
|---|:---:|---:|
| `TextVectorization` (vocab = 300,000 ، طول = 150) | (None, 150) | 0 |
| `Embedding` (بُعد ۳۲) | (None, 150, 32) | 9,600,000 |
| `GlobalAveragePooling1D` | (None, 32) | 0 |
| `Dense` (ReLU) | (None, 32) | 1,056 |
| `Dense` (Softmax) | (None, 3) | 99 |
| **مجموع** | | **9,601,155** (≈ 36.6 MB) |

## ⚙️ تنظیمات آموزش

| هایپرپارامتر | مقدار |
|---|:---:|
| `VOCAB_SIZE` | 300,000 |
| `MAX_LEN` | 150 |
| `EMBEDDING_DIM` | 32 |
| `BATCH_SIZE` | 128 |
| `EPOCHS` | 30 |
| Optimizer | Adam (`lr = 1e-4`) |
| Loss | `sparse_categorical_crossentropy` |

---

## 📊 نتایج

| معیار | Accuracy | Loss |
|---|:---:|:---:|
| Train (epoch 30) | 73.52٪ | 0.6115 |
| Validation (بهترین) | 70.74٪ | 0.6653 |
| **Test** | **69.86٪** | **0.6831** |

### 🔍 نمونه پیش‌بینی‌ها

| نظر | پیش‌بینی | اطمینان |
|---|:---:|:---:|
| سلام سریع رسید و کاملا سالم | ✅ recommended | 0.66 |
| محصول خراب بود و ایراد داشت | ❌ not_recommended | 0.71 |
| واقعا دیجیکالا عالیه | ✅ recommended | 0.91 |
| محصولات دیجیکالا بسیار گران است | ❌ not_recommended | 0.74 |
| عادی بود و بد نیست | ➖ no_idea | 0.79 |

---

## 🚀 استفاده از مدل

مدل را از لینک بالا دانلود کنید و کنار نوت‌بوک بگذارید. چون مدل از تابع سفارشی `clean_text` استفاده می‌کند، **باید پیش از بارگذاری تعریف شود**:

<div dir="ltr">

```python
import re, string
import tensorflow as tf

@tf.keras.utils.register_keras_serializable()
def clean_text(text):
    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r"<[^>]+>", " ")
    text = tf.strings.regex_replace(text, "[%s]" % re.escape(string.punctuation), "")
    text = tf.strings.regex_replace(text, r"\s+", " ")
    return tf.strings.strip(text)

model = tf.keras.models.load_model("model.keras")

labels = ["no_idea", "not_recommended", "recommended"]
reviews = ["سلام سریع رسید و کاملا سالم", "محصول خراب بود و ایراد داشت"]

probs = model.predict(tf.constant(reviews))
for review, p in zip(reviews, probs):
    print(review, "→", labels[p.argmax()], p.round(3))
```

</div>

## 📦 پیش‌نیازها

<div dir="ltr">

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib plotly
```

</div>

---

<div align="center">

ساخته‌شده با ❤️ برای پردازش زبان فارسی

</div>

</div>
