# weights_for_masters_degree_work

Веса для моей магистерской работы.

## Что здесь лежит

| Каталог / файл | Назначение |
|---|---|
| `Master_degree_artificial_inteligence1.ipynb` | Основной ноутбук (Google Colab) с кодом |
| `src/` | Переиспользуемый Python-код (появится позже) |
| `weights/` | Веса обученных моделей (хранятся через **Git LFS**) |
| `docs/` | Отчёты, схемы, картинки |

## Как веса хранятся на GitHub

Веса нейросети — файлы `.pt`, `.pth`, `.ckpt`, `.h5`, `.safetensors`, `.onnx` и т.д.
Передаются через **Git LFS**, потому что GitHub не принимает файлы больше 100 МБ.

Проверить, что LFS действительно забрал файл:

```bash
git lfs ls-files
```

## Рабочий цикл (Colab → GitHub)

**Скачивание кода и весов в Colab:**

```python
!git clone https://github.com/QtPunk23/weights_for_masters_degree_work.git
%cd weights_for_masters_degree_work
```

**Обновление репозитория из Colab (ноутбук + веса):**

```python
import os, shutil, subprocess

REPO = "/content/weights_for_masters_degree_work"
# ... обучение, веса лежат в REPO/weights/ ...

subprocess.run(["git", "-C", REPO, "add", "-A"], check=True)
subprocess.run(["git", "-C", REPO, "-c", "user.name=QtPunk23",
                "-c", "user.email=kolbasin.kolechka@mail.ru",
                "commit", "-m", "обучение: новая эпоха"], check=True)
subprocess.run(["git", "-C", REPO, "push"], check=True)
```

**Синхронизация локальной копии:**

```bash
git pull          # забрать изменения
git add -A        # добавить всё новое
git commit -m "описание"
git push          # отправить на GitHub
```

## Требования

- Git ≥ 2.x + **Git LFS** (`git lfs install` — уже выполнено в этом репозитории)
- Python 3.x, зависимости — в `requirements.txt`

---

*Место для описания темы, научного руководителя, задач и экспериментов — будет дополнено.*
