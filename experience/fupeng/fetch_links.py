import argparse
import datetime
import hashlib
import json
import os
import re
import time
from urllib.parse import parse_qs, urlparse

from curl_cffi import requests as creq

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
README_PATH = os.path.join(PROJECT_DIR, 'readme.md')
LINKS_JSON = os.path.join(PROJECT_DIR, 'links.json')
LINKS_TXT = os.path.join(PROJECT_DIR, 'links.txt')
LINKS_CSV = os.path.join(PROJECT_DIR, 'links.csv')
RAW_CACHE_DIR = '/tmp/joapi/v1_cache'

BIZ = 'MzkyNjQzMzY5OQ=='
GH = 'gh_423b608e0744'
API_URL = 'https://api.justoneapi.com/api/weixin/get-account-history-articles/v1'
TABS = ['ARTICLE', 'VIDEO', 'AUDIO', 'IMAGE']


def load_token():
    txt = open(README_PATH, encoding='utf-8').read()
    m = re.search(r'token[：:]\s*(\S+)', txt)
    if not m:
        raise RuntimeError('token not found in readme.md')
    return m.group(1).strip()


def shanghai_str(ts):
    if not ts:
        return ''
    try:
        ts = int(ts)
    except Exception:
        return ''
    if ts <= 0:
        return ''
    dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone(datetime.timedelta(hours=8)))
    return dt.strftime('%Y-%m-%d %H:%M:%S')


def clean_url(u):
    if not u:
        return ''
    u = u.replace('&amp;', '&').replace('\\/', '/').strip()
    if u.startswith('http://mp.weixin.qq.com'):
        u = 'https://' + u[len('http://'):]
    return u


def url_key_and_meta(u):
    q = parse_qs(urlparse(u).query)
    mid = q.get('mid', [''])[0]
    idx = q.get('idx', ['1'])[0] or '1'
    sn = q.get('sn', [''])[0]
    biz = q.get('__biz', [''])[0]
    if mid:
        return f'mid:{mid}:{idx}', mid, idx, sn, biz
    path = urlparse(u).path
    return f'path:{path}', '', '', '', biz


def load_store():
    if os.path.exists(LINKS_JSON):
        data = json.load(open(LINKS_JSON, encoding='utf-8'))
        arts = data.get('articles') or []
        if isinstance(arts, list):
            data['articles'] = {a['key']: a for a in arts if isinstance(a, dict) and 'key' in a}
        data.setdefault('tabs', {})
        data.setdefault('account', {'name': '付鹏的财经世界', 'biz': BIZ, 'gh_id': GH})
        return data
    return {
        'account': {'name': '付鹏的财经世界', 'biz': BIZ, 'gh_id': GH},
        'tabs': {},
        'articles': {},
    }


def save_store(store):
    arts = sorted(
        store['articles'].values(),
        key=lambda x: (x.get('send_time') or 0, x.get('key') or ''),
        reverse=True,
    )
    payload = {
        'account': store['account'],
        'updated_at': datetime.datetime.now(tz=datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S'),
        'total_unique': len(arts),
        'tabs': store['tabs'],
        'articles': arts,
    }
    tmp = LINKS_JSON + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, LINKS_JSON)

    with open(LINKS_TXT + '.tmp', 'w', encoding='utf-8') as f:
        for a in arts:
            f.write(a['url'] + '\n')
    os.replace(LINKS_TXT + '.tmp', LINKS_TXT)

    import csv
    with open(LINKS_CSV + '.tmp', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pub_time', 'title', 'url', 'mid', 'idx', 'item_show_type', 'sources'])
        for a in arts:
            w.writerow([
                a.get('pub_time') or '',
                a.get('title') or '',
                a.get('url') or '',
                a.get('mid') or '',
                a.get('idx') or '',
                a.get('item_show_type', ''),
                '|'.join(sorted(a.get('sources') or [])),
            ])
    os.replace(LINKS_CSV + '.tmp', LINKS_CSV)


def add_item(store, item, source):
    key, mid, idx, sn, biz = url_key_and_meta(item['url'])
    if biz and biz != BIZ:
        return False
    if not item['url'] or 'mp.weixin.qq.com' not in item['url']:
        return False
    tab_sources = item.get('sources') or []
    if key in store['articles']:
        existing = store['articles'][key]
        existing['sources'] = sorted(set(existing.get('sources', [])) | set(tab_sources))
        if not existing.get('digest') and item.get('digest'):
            existing['digest'] = item['digest']
        # prefer url with chksm
        if 'chksm=' not in existing.get('url', '') and 'chksm=' in item['url']:
            existing['url'] = item['url']
        return False
    store['articles'][key] = {
        'key': key,
        'mid': mid,
        'idx': idx,
        'sn': sn,
        'title': item.get('title') or '',
        'url': item['url'],
        'pub_time': item.get('pub_time') or '',
        'send_time': item.get('send_time') or 0,
        'digest': item.get('digest') or '',
        'item_show_type': item.get('item_show_type', ''),
        'sources': sorted(set(tab_sources)),
    }
    return True


def import_existing_local_files(store):
    # V1 pages 1-3 already fetched (paid) - NEVER re-request them
    offsets_after = ['']
    last_data = None
    for p in [1, 2, 3]:
        path = f'/tmp/joapi/v1_page_{p}.json'
        if not os.path.exists(path):
            continue
        raw = json.load(open(path, encoding='utf-8'))
        if raw.get('code') != 0:
            continue
        data = raw.get('data') or {}
        last_data = data
        offsets_after.append(data.get('next_offset') or '')
        arts = data.get('articles') or []
        for a in arts:
            am = a.get('appMsg') or {}
            di = am.get('detailInfo') or []
            if isinstance(di, dict):
                di = [di]
            for it in di:
                u = clean_url(it.get('contentUrl'))
                st = it.get('sendTime') or ((a.get('baseInfo') or {}).get('dateTime')) or 0
                add_item(store, {
                    'title': it.get('title'),
                    'url': u,
                    'send_time': st,
                    'pub_time': shanghai_str(st),
                    'digest': it.get('digest'),
                    'item_show_type': it.get('itemShowType'),
                    'sources': ['v1:ARTICLE'],
                }, 'v1:ARTICLE')
    if last_data is not None:
        tab_st = store['tabs'].setdefault('ARTICLE', {'next_offset': '', 'is_end': 0, 'pages': 0, 'done': False, 'seen_offsets': []})
        if tab_st.get('pages', 0) < 3:
            tab_st['next_offset'] = last_data.get('next_offset') or ''
            tab_st['pages'] = 3
            tab_st['is_end'] = last_data.get('is_end')
            tab_st['done'] = (last_data.get('is_end') == 1)
            tab_st['seen_offsets'] = list(dict.fromkeys(offsets_after[:-1]))

    # Also import album items already fetched for free
    for aid in ('4576052258760867844', '4400063382230417412'):
        ap = f'/tmp/fupeng_wx/album_{aid}.json'
        if not os.path.exists(ap):
            continue
        ad = json.load(open(ap, encoding='utf-8'))
        for it in ad.get('items') or []:
            u = clean_url(it.get('url'))
            ts = it.get('create_time')
            add_item(store, {
                'title': it.get('title'),
                'url': u,
                'send_time': int(ts) if ts else 0,
                'pub_time': shanghai_str(ts),
                'sources': [f'album:{aid}'],
            }, f'album:{aid}')


def parse_v1_response(raw):
    data = raw.get('data') or {}
    out = []
    for a in data.get('articles') or []:
        am = a.get('appMsg') or {}
        di = am.get('detailInfo') or []
        if isinstance(di, dict):
            di = [di]
        for it in di:
            st = it.get('sendTime') or ((a.get('baseInfo') or {}).get('dateTime')) or 0
            out.append({
                'title': it.get('title'),
                'url': clean_url(it.get('contentUrl')),
                'send_time': st,
                'pub_time': shanghai_str(st),
                'digest': it.get('digest'),
                'item_show_type': it.get('itemShowType'),
            })
    return out, data.get('next_offset') or '', data.get('is_end')


def run_tab(store, tab, max_pages, interval, token, extra_filter=None):
    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    st = store['tabs'].setdefault(tab, {
        'next_offset': '', 'is_end': 0, 'pages': 0, 'done': False, 'seen_offsets': [],
    })
    if st.get('done'):
        print(f'[{tab}] already done (pages={st["pages"]}). Skipping.', flush=True)
        return True

    sess = creq.Session(trust_env=True)
    sess.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    })

    cur = st.get('next_offset') or ''
    seen = set(st.get('seen_offsets') or [])
    # Mark current cursor as seen-input once we start processing it
    fetched_this_run = 0
    retries_301 = 0
    retries_302 = 0

    while fetched_this_run < max_pages:
        if cur in seen:
            print(f'[{tab}] SAFETY STOP: cursor is in seen_offsets (already pulled or repeated). Refusing to re-pull.', flush=True)
            save_store(store)
            return False

        payload = {
            'token': token,
            'username': GH,
            'offset': cur,
            'itemShowType': tab,
        }
        t0 = time.time()
        raw_dict = None
        err_msg = ''
        try:
            resp = sess.post(
                API_URL,
                data=payload,
                headers={'Content-Type': 'application/x-www-form-urlencoded'},
                impersonate='chrome124',
                timeout=120,
            )
            txt = resp.text.replace(token, '***')
            try:
                raw_dict = json.loads(txt)
            except Exception:
                err_msg = f'HTTP {resp.status_code} non-json: {txt[:160]}'
        except Exception as e:
            err_msg = f'EXC: {str(e)[:160]}'

        if raw_dict is None:
            retries_301 += 1
            print(f'[{tab}] net/parse err ({err_msg}); retry {retries_301} in 15s', flush=True)
            if retries_301 > 5:
                save_store(store)
                return False
            time.sleep(15)
            continue

        code = raw_dict.get('code')
        if code == 0:
            retries_301 = 0
            retries_302 = 0
            items, next_off, is_end = parse_v1_response(raw_dict)
            new_count = 0
            shown_items = items
            if extra_filter is not None:
                shown_items = [it for it in items if extra_filter(it)]
            for it in shown_items:
                it = dict(it)
                it['sources'] = [f'v1:{tab}']
                if add_item(store, it, f'v1:{tab}'):
                    new_count += 1

            # Save raw page backup in /tmp (no token)
            h = hashlib.md5((cur + '|' + tab).encode()).hexdigest()[:12]
            raw_path = os.path.join(RAW_CACHE_DIR, f'{tab}_{st["pages"] + 1:04d}_{h}.json')
            with open(raw_path, 'w', encoding='utf-8') as f:
                json.dump(raw_dict, f, ensure_ascii=False)

            input_off = cur
            seen.add(input_off)
            st['seen_offsets'] = sorted(seen)
            st['pages'] = st.get('pages', 0) + 1
            st['is_end'] = is_end
            st['next_offset'] = next_off
            fetched_this_run += 1

            # Termination conditions: is_end==1 OR empty next_offset OR next_offset repeats input offset
            # (only treat next_off == cur as end when items are empty or is_end is truthy/non-zero? Check carefully)
            done = False
            if is_end == 1:
                done = True
            elif not next_off:
                done = True
            elif next_off == input_off and input_off != '':
                done = True
            elif next_off in seen:
                # Cursor repeated an older cursor -> cycle, stop to avoid infinite paid loop
                done = True
            elif len(items) == 0 and is_end != 0:
                done = True

            if done:
                st['done'] = True

            save_store(store)
            first_t = items[0]['pub_time'] if items else '-'
            last_t = items[-1]['pub_time'] if items else '-'
            print(
                f'[{tab}] page_seq={st["pages"]} OK items={len(items)} new_unique={new_count} '
                f'is_end={is_end} range=[{last_t} ~ {first_t}] total_links={len(store["articles"])} '
                f'done={done} ({round(time.time() - t0, 2)}s)',
                flush=True,
            )
            if done:
                return True

            cur = next_off
            time.sleep(interval)
            continue

        # Non-zero business codes
        msg = f'code={code} msg={raw_dict.get("message")}'
        if code in (100, 400, 600, 601, 602):
            print(f'[{tab}] FATAL {msg}; stopping without advancing cursor.', flush=True)
            save_store(store)
            return False
        if code == 303:
            print(f'[{tab}] DAILY QUOTA EXCEEDED {msg}; stopping without advancing cursor.', flush=True)
            save_store(store)
            return False
        if code == 302:
            retries_302 += 1
            print(f'[{tab}] rate limited {msg}; sleep 45s (retry {retries_302})', flush=True)
            if retries_302 > 5:
                save_store(store)
                return False
            time.sleep(45)
            continue

        # 301 collect failed or 500/503
        retries_301 += 1
        wait = min(60, 10 * retries_301)
        print(f'[{tab}] {msg}; retry same cursor in {wait}s (attempt {retries_301})', flush=True)
        if retries_301 > 5:
            save_store(store)
            print(f'[{tab}] too many consecutive failures; stopped cleanly at checkpoint.', flush=True)
            return False
        time.sleep(wait)

    print(f'[{tab}] reached --max-pages={max_pages} for this invocation; checkpoint saved (next_offset ready, will NOT re-pull).', flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tab', default='ARTICLE', choices=TABS)
    ap.add_argument('--max-pages', type=int, default=40)
    ap.add_argument('--interval', type=float, default=4.0)
    ap.add_argument('--skip-import', action='store_true')
    args = ap.parse_args()

    token = load_token()
    store = load_store()
    if not args.skip_import:
        import_existing_local_files(store)
        save_store(store)
        print(f'Initial import: total unique links = {len(store["articles"])}, ARTICLE state = {store["tabs"].get("ARTICLE")}', flush=True)

    finished = run_tab(store, args.tab, args.max_pages, args.interval, token)
    print(f'RUN_RESULT tab={args.tab} finished={finished} total_unique={len(store["articles"])}', flush=True)


if __name__ == '__main__':
    main()
