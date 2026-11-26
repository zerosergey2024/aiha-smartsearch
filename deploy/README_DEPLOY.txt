AIha SmartSearch VPS release - 26 November 2026

CONTENTS: code + pre-built 136040-offer SQLite catalog + tests + systemd unit.
No API key, no personal/private logs, no source XML. The catalog is only for
competition demo. IMPORTANT: do not upload this ZIP to public GitHub.

Target: Ubuntu 24.04 / Python 3.12 / nginx and certbot already installed.
Service binds to 127.0.0.1:8501, site smartsearch.aiha-ai.ru uses nginx proxy.

INSTALL ON SERVER AS ROOT (after `scp ZIP root@85.198.82.247:/tmp/`):

  apt-get update
  apt-get install -y unzip python3-venv
  id smartsearch >/dev/null 2>&1 || useradd --system --home-dir /var/lib/aiha-smartsearch --shell /usr/sbin/nologin smartsearch
  install -d -o root -g root -m 755 /opt/aiha-smartsearch
  install -d -o smartsearch -g smartsearch -m 750 /opt/aiha-smartsearch/data /var/lib/aiha-smartsearch
  unzip -o /tmp/AIha_SmartSearch_VPS_release.zip -d /opt/aiha-smartsearch
  chown -R smartsearch:smartsearch /opt/aiha-smartsearch/data
  chmod 750 /opt/aiha-smartsearch/data
  python3 -m venv /opt/aiha-smartsearch/.venv
  /opt/aiha-smartsearch/.venv/bin/python -m pip install --upgrade pip
  /opt/aiha-smartsearch/.venv/bin/python -m pip install -r /opt/aiha-smartsearch/requirements-server.txt
  cd /opt/aiha-smartsearch
  .venv/bin/python -m pytest -q tests

CONFIGURE API KEY (on VPS shell, input hidden):

  install -o root -g smartsearch -m 640 /dev/null /etc/aiha-smartsearch.env
  read -rsp 'DeepSeek API key: ' SECRET; echo
  printf 'DEEPSEEK_API_KEY=%s\nDEEPSEEK_MODEL=deepseek-flash\nSMARTSEARCH_PUBLIC=1\nSMARTSEARCH_DAILY_LLM_LIMIT=40\nSMARTSEARCH_ENABLE_SEMANTIC=0\n' "$SECRET" > /etc/aiha-smartsearch.env
  unset SECRET
  chmod 640 /etc/aiha-smartsearch.env

START SERVICE:

  cp /opt/aiha-smartsearch/deploy/smartsearch.service /etc/systemd/system/smartsearch.service
  systemctl daemon-reload
  systemctl enable --now smartsearch
  systemctl status smartsearch --no-pager
  curl -fsS http://127.0.0.1:8501/_stcore/health

NGINX: never overwrite existing TLS config without inspecting it first.
  cat /etc/nginx/sites-available/smartsearch
  nginx -T | grep -n -A 30 -B 5 'server_name smartsearch.aiha-ai.ru'
Use deploy/nginx_location_example.conf as reference to replace ONLY
existing HTTPS server location /, keeping certbot lines. Then:
  nginx -t && systemctl reload nginx
  curl -I https://smartsearch.aiha-ai.ru/

SECURITY: public quota caps admitted DeepSeek searches globally to 40/day UTC,
but model may retry up to 2 API calls per admission, and this is not a
monetary limit. Set a hard spending/balance limit in DeepSeek dashboard too.
E5 checkbox is disabled on VPS to avoid loading torch on 4 GiB RAM.
The event dashboard is visible publicly; do not enter personal data.
