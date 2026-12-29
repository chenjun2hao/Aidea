import argparse
import concurrent.futures as cf
import datetime
import html as htmlmod
import json
import os
import random
import re
import threading
import time

from bs4 import BeautifulSoup
from curl_cffi import requests as creq
from markdownify import markdownify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LINKS_JSON = os.path.join(BASE_DIR, 'links.json')
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, 'doc')
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'

_thread_local = threading.local()


def get_session():
    s = getattr(_thread_local, 'session', None)
    if s is None:
        s = creq.Session(trust_env=False)
        s.headers.update({
            'User-Agent': UA,
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        })
        _thread_local.session = s
    return s


def reset_session():
    s = getattr(_thread_local, 'session', None)
    if s is not None:
        try:
            s.close()
        except Exception:
            pass
    _thread_local.session = None


def decode_js_string(s):
    def repl(m):
        esc = m.group(1)
        if esc.startswith('x'):
            try:
                return chr(int(esc[1:], 16))
            except Exception:
                return ''
        if esc.startswith('u'):
            try:
                return chr(int(esc[1:], 16))
            except Exception:
                return ''
        mapping = {
            'n': '\n', 'r': '\r', 't': '\t', 'b': '\b', 'f': '\f', 'v': '\v',
            "'": "'", '"': '"', '\\': '\\', '/': '/',
        }
        return mapping.get(esc, esc)
    return re.sub(r'\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)', repl, s, flags=re.S)


def extract_js_var(h, names):
    for name in names:
        pat = r'(?<![\w$.])(?:window\.)?' + re.escape(name) + r'\s*=\s*'
        m = re.search(pat + r'\'((?:\\.|[^\'\\])*)\'', h)
        if m:
            return decode_js_string(m.group(1))
        m = re.search(pat + r'"((?:\\.|[^"\\])*)"', h)
        if m:
            return decode_js_string(m.group(1))
        # chained assignment like window.msg_title = window.title = '...'
        m = re.search(r'window\.' + re.escape(name) + r'\s*=\s*(?:[\w.]+\s*=\s*)*\'((?:\\.|[^\'\\])*)\'', h)
        if m:
            return decode_js_string(m.group(1))
    return ''


def ts_to_shanghai(ts):
    try:
        ts = int(str(ts).strip())
        if ts <= 0:
            return ''
        return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        return ''


def clean_md(md):
    md = md.replace('\u200b', '').replace('\ufeff', '')
    md = re.sub(r'[ \t]+\n', '\n', md)
    md = re.sub(r'\n[ \t]+', '\n', md)
    md = re.sub(r'\n{3,}', '\n\n', md)
    return md.strip()


def html_fragment_to_md(html_str):
    md = markdownify(html_str, heading_style='ATX', bullets='-', strip=['style', 'script'])
    return clean_md(md)


def parse_normal_content(soup, h):
    content = soup.select_one('#js_content')
    if content is None:
        return None, ''
    for tag in content.select('script, style, svg, noscript, mp-common-profile'):
        tag.decompose()
    for img in list(content.find_all('img')):
        src = img.get('data-src') or img.get('src') or ''
        src = htmlmod.unescape(src).strip()
        if not src or src.startswith('data:'):
            img.decompose()
            continue
        if src.startswith('http://mmbiz.qpic.cn'):
            src = 'https://' + src[len('http://'):]
        for attr in list(img.attrs.keys()):
            del img.attrs[attr]
        img['src'] = src
        img['alt'] = '图片'
    for br in content.find_all('br'):
        br.replace_with('\n')
    md = html_fragment_to_md(str(content))
    plain_len = len(content.get_text(strip=True))
    return md, plain_len


def parse_picture_page(soup, h):
    # Extract picture_page_info_list [...] via bracket matching
    imgs = []
    m = re.search(r'picture_page_info_list\s*:\s*\[', h)
    if m:
        i = h.find('[', m.start())
        depth = 0
        in_q = None
        esc = False
        end = None
        for j in range(i, min(len(h), i + 2000000)):
            c = h[j]
            if esc:
                esc = False
                continue
            if c == '\\':
                esc = True
                continue
            if in_q:
                if c == in_q:
                    in_q = None
                continue
            if c in ('"', "'"):
                in_q = c
            elif c == '[':
                depth += 1
            elif c == ']':
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is not None:
            arr_txt = h[i:end + 1]
            # split top-level {...} blocks
            blocks = []
            d = 0
            q = None
            e2 = False
            bstart = None
            for k, ch in enumerate(arr_txt):
                if e2:
                    e2 = False
                    continue
                if ch == '\\':
                    e2 = True
                    continue
                if q:
                    if ch == q:
                        q = None
                    continue
                if ch in ('"', "'"):
                    q = ch
                elif ch == '{':
                    if d == 0:
                        bstart = k
                    d += 1
                elif ch == '}':
                    d -= 1
                    if d == 0 and bstart is not None:
                        blocks.append(arr_txt[bstart:k + 1])
                        bstart = None
            for blk in blocks:
                cm = re.search(r"cdn_url\s*:\s*'((?:\\.|[^'\\])*)'", blk)
                if not cm:
                    cm = re.search(r'cdn_url\s*:\s*"((?:\\.|[^"\\])*)"', blk)
                if cm:
                    u = htmlmod.unescape(decode_js_string(cm.group(1))).replace('\\/', '/')
                    if u.startswith('http') and u not in imgs:
                        imgs.append(u)

    # Extract desc: pick the longest non-empty desc field
    desc_text = ''
    candidates = []
    for dm in re.finditer(r"\bdesc\s*:\s*'((?:\\.|[^'\\])*)'", h):
        raw = decode_js_string(dm.group(1))
        raw = htmlmod.unescape(raw)
        candidates.append(raw)
    # Also consider og:description meta
    ogd = soup.find('meta', property='og:description')
    if ogd and ogd.get('content'):
        raw = htmlmod.unescape(decode_js_string(ogd['content']))
        candidates.append(raw)

    best_score = 0
    for raw in candidates:
        if 'preview_percent' in raw or len(raw.strip()) < 8:
            continue
        md = html_fragment_to_md(raw)
        # strip markdown links target noise for scoring, keep text
        plain = BeautifulSoup(raw, 'html.parser').get_text(' ', strip=True)
        score = len(plain)
        if score > best_score:
            best_score = score
            desc_text = md

    parts = []
    if desc_text:
        parts.append(desc_text)
    if imgs:
        parts.append(f'## 图片（共 {len(imgs)} 张）')
        for idx, u in enumerate(imgs, 1):
            parts.append(f'![图片 {idx}]({u})')
    return clean_md('\n\n'.join(parts)), len(imgs)


def sanitize_filename_part(s, max_len=50):
    s = (s or '').replace('\u200b', '').replace('\ufeff', '')
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', '_', s)
    s = re.sub(r'\s+', ' ', s).strip().strip('.')
    s = s.replace(' ', '_')
    if len(s) > max_len:
        s = s[:max_len].rstrip('_')
    return s or 'untitled'


def yaml_str(s):
    return json.dumps(s or '', ensure_ascii=False)


class RetryableFetchError(Exception):
    pass


def fetch_and_parse(a):
    url = a['url']
    if url.startswith('http://'):
        url = 'https://' + url[len('http://'):]
    last_err = None
    for attempt in range(1, 5):
        s = get_session()
        try:
            r = s.get(url, impersonate='chrome124', timeout=60)
            h = r.text
            is_verify = ('环境异常' in h and '完成验证' in h) or ('js_content' not in h and 'picture_page_info_list' not in h and '该内容已被发布者删除' not in h and '此内容因违规无法查看' not in h and len(h) < 300000)
            if r.status_code in (429, 500, 502, 503, 504) or is_verify:
                last_err = f'HTTP {r.status_code} verify_or_block (len={len(h)})'
                reset_session()
                time.sleep(min(45, 8 * attempt) + random.uniform(0, 4))
                continue

            soup = BeautifulSoup(h, 'html.parser')
            title = ''
            t_el = soup.select_one('#activity-name')
            if t_el:
                title = t_el.get_text(' ', strip=True)
            if not title:
                og = soup.find('meta', property='og:title')
                if og and og.get('content'):
                    title = htmlmod.unescape(og.get('content', '')).strip()
            if not title or title == '微信公众平台':
                title = extract_js_var(h, ['msg_title']) or extract_js_var(h, ['title']) or title
            if not title or title == '微信公众平台':
                title = a.get('title') or 'untitled'
            title = title.replace('​', '').replace('﻿', '').strip()

            account = ''
            n_el = soup.select_one('#js_name')
            if n_el:
                account = n_el.get_text(' ', strip=True)
            if not account:
                account = extract_js_var(h, ['nickname']) or '付鹏的财经世界'

            author = ''
            a_el = soup.select_one('#js_author_name')
            if a_el:
                author = a_el.get_text(' ', strip=True)
            if not author:
                ma = soup.find('meta', attrs={'name': 'author'})
                if ma:
                    author = ma.get('content', '')

            ct = extract_js_var(h, ['ct'])
            pub_time = ts_to_shanghai(ct) or a.get('pub_time') or ''
            if not pub_time:
                m_ct = re.search(r"create_time\s*:\s*'(\d{4}-\d{2}-\d{2}[^']*)'", h)
                if m_ct:
                    pub_time = m_ct.group(1)

            deleted_reason = ''
            for marker in ('该内容已被发布者删除', '此内容因违规无法查看', '该公众号已被封禁', '此账号已被封禁', '内容已被删除', '该内容已被删除', '此内容已被删除'):
                if marker in h:
                    deleted_reason = marker
                    break

            item_show_type = ''
            ist_m = re.search(r"window\.item_show_type\s*=\s*'([^']*)'", h) or re.search(r"var item_show_type\s*=\s*'(\d*)'", h)
            if ist_m:
                item_show_type = ist_m.group(1)

            page_type = 'article'
            extra = {}
            if deleted_reason:
                status = 'deleted_or_blocked'
                body_md = f'> 原文当前不可访问：{deleted_reason}\n'
            else:
                md, plain_len = parse_normal_content(soup, h)
                if md is not None and (len(md) > 30 or plain_len > 10):
                    body_md = md
                else:
                    # picture / comic / share page
                    p_md, n_imgs = parse_picture_page(soup, h)
                    if p_md:
                        body_md = p_md
                        page_type = 'picture_share'
                        extra['image_count'] = n_imgs
                    elif md is not None:
                        body_md = md or '> （正文为空，可能为纯音频/视频内容，请打开原文链接查看）\n'
                        page_type = 'article_empty_or_media'
                    else:
                        # no js_content and no picture info -> treat as retryable (possible verification page)
                        last_err = f'unknown page structure len={len(h)}'
                        reset_session()
                        time.sleep(min(45, 10 * attempt) + random.uniform(0, 5))
                        continue
                status = 'ok'

            if body_md is None:
                body_md = ''

            date_part = (pub_time[:10] if len(pub_time) >= 10 else 'unknown-date')
            mid = a.get('mid') or ''
            idx = str(a.get('idx') or '1')
            fname = f'{date_part}_{mid}_{idx}_{sanitize_filename_part(title)}.md'

            fm = [
                '---',
                f'title: {yaml_str(title)}',
                f'account: {yaml_str(account)}',
                f'author: {yaml_str(author)}',
                f'publish_time: {yaml_str(pub_time)}',
                f'source_url: {yaml_str(url)}',
                f'mid: {yaml_str(mid)}',
                f'idx: {yaml_str(idx)}',
                f'page_type: {yaml_str(page_type)}',
                f'status: {yaml_str(status)}',
            ]
            if extra.get('image_count') is not None:
                fm.append(f"image_count: {extra['image_count']}")
            fm.append('---')

            full_md = '\n'.join(fm) + f'\n\n# {title}\n\n' + body_md.strip() + '\n'
            return {
                'ok': True,
                'filename': fname,
                'content': full_md,
                'status': status,
                'page_type': page_type,
                'title': title,
                'pub_time': pub_time,
                'chars': len(body_md),
                'attempt': attempt,
            }
        except Exception as e:
            last_err = f'EXC {type(e).__name__}: {str(e)[:120]}'
            reset_session()
            time.sleep(min(30, 5 * attempt) + random.uniform(0, 3))

    return {'ok': False, 'url': url, 'title': a.get('title'), 'error': last_err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only-url-substr', default='')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    store = json.load(open(LINKS_JSON, encoding='utf-8'))
    arts = store.get('articles') or []

    # Detect already downloaded (mid, idx) from filenames
    existing = set()
    for fn in os.listdir(args.out_dir):
        if not fn.endswith('.md'):
            continue
        m = re.match(r'\d{4}-\d{2}-\d{2}_(\d+)_(\d+)_', fn)
        if m:
            existing.add((m.group(1), m.group(2)))

    todo = []
    for a in arts:
        key = (str(a.get('mid') or ''), str(a.get('idx') or '1'))
        if key in existing:
            continue
        if args.only_url_substr and args.only_url_substr not in a['url']:
            continue
        todo.append(a)

    # Sort chronologically ascending for nicer logs
    todo.sort(key=lambda x: (x.get('send_time') or 0, x.get('mid') or ''))
    if args.limit > 0:
        todo = todo[:args.limit]

    print(f'Total links: {len(arts)}, already in doc: {len(existing)}, to fetch this run: {len(todo)}', flush=True)
    if not todo:
        return

    done_count = 0
    ok_count = 0
    deleted_count = 0
    failed = []
    lock = threading.Lock()

    def worker(a):
        res = fetch_and_parse(a)
        if res['ok']:
            path = os.path.join(args.out_dir, res['filename'])
            tmp = path + f'.tmp.{threading.get_ident()}'
            with open(tmp, 'w', encoding='utf-8') as f:
                f.write(res['content'])
            os.replace(tmp, path)
            time.sleep(random.uniform(0.8, 2.0))
        return res

    t_start = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, a): a for a in todo}
        for fut in cf.as_completed(futs):
            res = fut.result()
            with lock:
                done_count += 1
                if res['ok']:
                    if res['status'] == 'ok':
                        ok_count += 1
                    else:
                        deleted_count += 1
                    print(
                        f"[{done_count}/{len(todo)}] OK ({res['status']}/{res['page_type']}) chars={res['chars']} "
                        f"{res['pub_time']} | {res['filename'][:90]}",
                        flush=True,
                    )
                else:
                    failed.append(res)
                    print(f"[{done_count}/{len(todo)}] FAIL {res.get('title')} -> {res.get('error')} | {res.get('url')[:90]}", flush=True)

    summary = {
        'finished_at': datetime.datetime.now(tz=datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_sec': round(time.time() - t_start, 1),
        'requested_this_run': len(todo),
        'saved_ok': ok_count,
        'saved_deleted_or_blocked': deleted_count,
        'failed_count': len(failed),
        'failed': failed,
    }
    if args.out_dir == DEFAULT_OUT_DIR:
        with open(os.path.join(BASE_DIR, 'doc_fetch_report.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print('SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'failed'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
