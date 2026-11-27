# AIha SmartSearch — выпуск-кандидат 12 (27.11.2026)

**НЕ заменяет публичный сервер, НЕ включает app.py и не содержит БД, E5-индекс, модели или ключи.**

## Принятая проверка
Локальный Cloud/DeepSeek UI: управление задачами, Weeek «Задачи» как 1 основное предложение,
2 проверенные сопутствующие позиции, 6,58 с, LLM-оценка без fallback.
Это **один** качественный сценарий. 100% coverage — полнота проверки кандидатов,
а НЕ точность поиска на каталоге. В этой версии исправлены только подписи счётчиков
и проверка целостности E5 для отдельной серверной staging-копии.

## Windows / PowerShell — подготовка файлов

В корне локального репозитория распаковать архив с заменой файлов (сделайте backup).
Затем выполнить `python -m pytest -q tests` и:

```powershell
python deploy/make_rc_manifest.py --db data/catalog.sqlite --index data/e5_families.npz --output data/rc_integrity.json
scp .\data\e5_families.npz root@85.198.82.247:/tmp/e5_families.npz
scp .\data\rc_integrity.json root@85.198.82.247:/tmp/rc_integrity.json
scp .\AIha_SmartSearch_release_candidate_stage12.zip root@85.198.82.247:/tmp/
```

Для этой команды положите скачанный ZIP в корень репозитория или укажите его путь
из папки «Загрузки». **Не отправляйте API-ключ в чат.**

## Ubuntu VPS — только STAGING на localhost:8505

Подключитесь по SSH и выполните под root, не останавливая `smartsearch.service`.

```bash
set -e
install -d -o root -g root -m 755 /opt/aiha-smartsearch-rc
install -d -o smartsearch -g smartsearch -m 750 /opt/aiha-smartsearch-rc/data
unzip -o /tmp/AIha_SmartSearch_release_candidate_stage12.zip -d /opt/aiha-smartsearch-rc
cp /opt/aiha-smartsearch/data/catalog.sqlite /opt/aiha-smartsearch-rc/data/catalog.sqlite
cp /tmp/e5_families.npz /opt/aiha-smartsearch-rc/data/
cp /tmp/rc_integrity.json /opt/aiha-smartsearch-rc/data/
chown -R smartsearch:smartsearch /opt/aiha-smartsearch-rc/data
python3 -m venv /opt/aiha-smartsearch-rc/.venv
/opt/aiha-smartsearch-rc/.venv/bin/python -m pip install -U pip
/opt/aiha-smartsearch-rc/.venv/bin/python -m pip install -r /opt/aiha-smartsearch-rc/requirements-server.txt
cd /opt/aiha-smartsearch-rc
.venv/bin/python deploy/preflight_rc.py --repair-mtime
```

Если SHA256 НЕ СОВПАЛ: серверная SQLite отличается от локальной. **Не обходите
проверку и не перестраивайте индекс с другим каталогом.** Скопируйте с ПК точную
`data/catalog.sqlite` в staging-папку и повторите preflight. Живая БД не меняется.

### E5 на 4 ГиБ VPS

Старое `requirements-server.txt` не содержало PyTorch/E5.  CPU-версия torch +
sentence-transformers может потребовать заметную RAM/дисковое пространство.
Сначала выполните `free -h`, `df -h /opt`, `systemctl status smartsearch --no-pager`.
Затем под root:

```bash
cd /opt/aiha-smartsearch-rc
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-e5.txt
install -d -o smartsearch -g smartsearch -m 750 /var/lib/aiha-smartsearch/huggingface
runuser -u smartsearch -- env HOME=/var/lib/aiha-smartsearch HF_HOME=/var/lib/aiha-smartsearch/huggingface \
  /opt/aiha-smartsearch-rc/.venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')"
runuser -u smartsearch -- env HOME=/var/lib/aiha-smartsearch HF_HOME=/var/lib/aiha-smartsearch/huggingface \
  /opt/aiha-smartsearch-rc/.venv/bin/python -c "from semantic_index import load_index,load_encoder; a=load_index(); print('E5 rows',len(a['rows'])); load_encoder(a['manifest']['model']); print('E5 model ready')"
.venv/bin/python -m pytest -q tests
```

*Если E5 не загружается либо нагрузка ухудшает основной сервис, НЕ переключайте
продакшен: без E5 это уже другая архитектура.*

### Изолированный запуск и тест

```bash
cp deploy/smartsearch-rc.service /etc/systemd/system/smartsearch-rc.service
systemctl daemon-reload
systemctl start smartsearch-rc
systemctl status smartsearch-rc --no-pager
curl -fsS http://127.0.0.1:8505/_stcore/health
journalctl -u smartsearch-rc -n 40 --no-pager
```

Через SSH с Windows создайте туннель `ssh -L 8505:127.0.0.1:8505 root@85.198.82.247`.
Откройте **http://127.0.0.1:8505**, повторите управление задачами, CRM и СЭД;
в «Техническом аудите» требуется **`retrieval: FTS5 + E5`** и успешная
LLM-оценка. Убедитесь, что исходный сайт отвечает по HTTPS.

Публичный `smartsearch.service` и конфигурацию nginx здесь **не изменяем**.
Решение о переключении принимается только после подтверждения работоспособности
и памяти. Откат: `systemctl stop smartsearch-rc`; старый сервис продолжает работать.
