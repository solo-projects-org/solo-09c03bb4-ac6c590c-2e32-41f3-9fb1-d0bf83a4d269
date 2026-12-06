"""Flask 端点与供数语义测试。"""
import io
import sqlite3
import sys
import threading
from html.parser import HTMLParser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.web as web
from app.core import (
    compatible_serving_interval,
    consistent_rounding,
    per_100g_interval,
)
from app.csvio import (
    build_output_csv,
    compute_outputs,
    parse_label_csv,
    row_from_record,
)
from app.web import (
    PREVIEW_LIMIT,
    create_app,
    load_stored_intervals,
    snapshot_active_batch,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "app" / "samples"
VALID_CSV = (SAMPLE_DIR / "sample_valid.csv").read_bytes()
INVALID_CSV = (SAMPLE_DIR / "sample_invalid.csv").read_bytes()
LARGE_CSV = (SAMPLE_DIR / "sample_large.csv").read_bytes()

CSV_A = "商品,成分,标示份重,每份含量,每百克含量\n商品甲,蛋白质,30.0,2.40,8.00\n"
CSV_B = "商品,成分,标示份重,每份含量,每百克含量\n商品乙,蛋白质,40.00,5.000,12.50\n"


@pytest.fixture()
def env(tmp_path):
    db_path = str(tmp_path / "test.db")
    app = create_app(db_path)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client, db_path


def upload(client, data, filename="batch.csv"):
    return client.post(
        "/upload",
        data={"file": (io.BytesIO(data), filename)},
        content_type="multipart/form-data",
    )


def expected_body(csv_text, precision):
    rows = parse_label_csv(csv_text)
    _, outputs = compute_outputs(rows, precision)
    return build_output_csv(rows, outputs, precision)


class TestBasics:
    def test_index_without_batch(self, env):
        client, _ = env
        r = client.get("/")
        assert r.status_code == 200
        assert "尚无生效批次" in r.get_data(as_text=True)

    def test_download_without_batch_404(self, env):
        client, _ = env
        assert client.get("/download?precision=1").status_code == 404

    def test_precision_validation(self, env):
        client, _ = env
        upload(client, VALID_CSV)
        for bad in ["4", "-1", "abc", ""]:
            assert client.get(f"/download?precision={bad}").status_code == 400
        for good in ["0", "1", "2", "3"]:
            assert client.get(f"/download?precision={good}").status_code == 200


class TestUploadAndDownload:
    def test_valid_batch_activates(self, env):
        client, _ = env
        r = upload(client, VALID_CSV, "valid.csv")
        assert r.status_code == 302
        r = client.get("/")
        text = r.get_data(as_text=True)
        assert "批次 #1" in text and "valid.csv" in text
        assert "3 个商品" in text or "3 个商品".replace(" ", "") in text.replace(" ", "")

    def test_download_content_each_precision(self, env):
        client, _ = env
        upload(client, VALID_CSV)
        expected = {
            0: ["8", "4", "70", "", "5", "75", "80", "4"],
            1: ["8.0", "4.0", "70.0", "12.5", "5.0", "75.0", "80.0", "4.0"],
            2: ["", "", "", "12.50", "5.00", "", "80.00", "4.00"],
            3: ["", "", "", "", "", "", "80.000", "4.000"],
        }
        for p, col in expected.items():
            r = client.get(f"/download?precision={p}")
            assert r.status_code == 200
            assert r.headers["Content-Disposition"].endswith(f"_p{p}.csv")
            body = r.data.decode("utf-8-sig")
            lines = [ln.split(",") for ln in body.strip().splitlines()]
            assert lines[0] == ["商品", "成分", "每百克含量"]
            assert [ln[2] for ln in lines[1:]] == col

    def test_download_has_bom(self, env):
        client, _ = env
        upload(client, VALID_CSV)
        r = client.get("/download?precision=1")
        assert r.data.startswith(b"\xef\xbb\xbf")

    def test_invalid_batch_rejected_old_keeps_serving(self, env):
        client, _ = env
        upload(client, VALID_CSV)
        before = client.get("/download?precision=1").data
        r = upload(client, INVALID_CSV, "invalid.csv")
        assert r.status_code == 400
        text = r.get_data(as_text=True)
        assert "整批已退回" in text and "测试饼干" in text and "正常饼干" not in text
        # 原表继续供数，内容不变
        after = client.get("/download?precision=1")
        assert after.status_code == 200 and after.data == before
        assert "batch1" in after.headers["Content-Disposition"]

    def test_replacement_switches_atomically(self, env):
        client, _ = env
        upload(client, CSV_A.encode(), "a.csv")
        upload(client, CSV_B.encode(), "b.csv")
        r = client.get("/download?precision=1")
        assert "batch2" in r.headers["Content-Disposition"]
        body = r.data.decode("utf-8-sig")
        assert "商品乙" in body and "商品甲" not in body

    def test_malformed_csv_rejected(self, env):
        client, _ = env
        r = upload(client, "商品,成分\n甲,蛋白质\n".encode())
        assert r.status_code == 400
        assert "缺少必需列" in r.get_data(as_text=True)
        r = upload(client, CSV_A.replace("2.40", "abc").encode())
        assert r.status_code == 400
        assert "第 2 行" in r.get_data(as_text=True)
        r = upload(client, "not utf8 \xff\xfe".encode("latin-1"))
        assert r.status_code == 400

    def test_no_file(self, env):
        client, _ = env
        r = client.post("/upload", data={}, content_type="multipart/form-data")
        assert r.status_code == 302  # 回到首页并提示


class TestSamples:
    def test_sample_download(self, env):
        client, _ = env
        assert client.get("/sample/valid.csv").status_code == 200
        assert client.get("/sample/invalid.csv").status_code == 200
        assert client.get("/sample/large.csv").status_code == 200
        assert client.get("/sample/other.csv").status_code == 404

    def test_load_valid_sample(self, env):
        client, _ = env
        r = client.post("/load_sample/valid")
        assert r.status_code == 302
        assert client.get("/download?precision=1").status_code == 200

    def test_load_invalid_sample_rejected(self, env):
        client, _ = env
        r = client.post("/load_sample/invalid")
        assert r.status_code == 400
        assert "测试饼干" in r.get_data(as_text=True)
        assert client.get("/download?precision=1").status_code == 404


class TestServingSemantics:
    def test_snapshot_isolated_from_later_replacement(self, env):
        """取数开始时的快照不受随后换报影响。"""
        client, db_path = env
        upload(client, CSV_A.encode(), "a.csv")
        batch, rows = snapshot_active_batch(db_path)
        assert batch["filename"] == "a.csv"
        upload(client, CSV_B.encode(), "b.csv")  # 换报生效
        label_rows = [row_from_record(r) for r in rows]
        _, outputs = compute_outputs(label_rows, 1)
        text = build_output_csv(label_rows, outputs, 1)
        assert "商品甲" in text and "商品乙" not in text

    def test_concurrent_downloads_during_reupload(self, env):
        """换报期间下载不中断，且每份文件只含单一批次。"""
        client, _ = env
        upload(client, CSV_A.encode(), "a.csv")
        big_a = "商品,成分,标示份重,每份含量,每百克含量\n" + "".join(
            f"甲{i},蛋白质,30.0,2.40,8.00\n" for i in range(60)
        )
        big_b = "商品,成分,标示份重,每份含量,每百克含量\n" + "".join(
            f"乙{i},蛋白质,40.00,5.000,12.50\n" for i in range(60)
        )
        upload(client, big_a.encode(), "big_a.csv")
        expected = {
            expected_body(big_a, 1),
            expected_body(big_b, 1),
        }
        results, errors = [], []

        def uploader(csv_text, name):
            c = app_client()
            for i in range(4):
                c.post(
                    "/upload",
                    data={"file": (io.BytesIO(csv_text.encode()), f"{name}{i}.csv")},
                    content_type="multipart/form-data",
                )

        def downloader():
            c = app_client()
            for _ in range(20):
                r = c.get("/download?precision=1")
                if r.status_code != 200:
                    errors.append(r.status_code)
                else:
                    results.append(r.data.decode("utf-8-sig"))

        app_client = client.application.test_client
        threads = [
            threading.Thread(target=uploader, args=(big_a, "a")),
            threading.Thread(target=uploader, args=(big_b, "b")),
            *[threading.Thread(target=downloader) for _ in range(6)],
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(results) == 120
        for body in results:
            assert body in expected  # 每份文件完整等于某一批，绝不混杂


class _PreviewParser(HTMLParser):
    """从首页 HTML 中抽取预览表的行与单元格文本。"""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._in_table, self._in_cell = [], None, False, False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._in_table = not self.rows  # 只取第一张表（预览表）
        elif not self._in_table:
            return
        elif tag == "tr":
            self._row = []
        elif tag == "td" and self._row is not None:
            self._in_cell = True
            self._row.append("")
        elif tag == "span" and self._in_cell:
            pass  # 留空单元格的 "—" 由强调文本表示，结果按空串处理

    def handle_endtag(self, tag):
        if tag == "table":
            self._in_table = False
        elif not self._in_table:
            return
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
        elif tag == "td":
            self._in_cell = False

    def handle_data(self, data):
        if self._in_cell and self._row is not None:
            self._row[-1] += data.strip()


def preview_rows(html):
    p = _PreviewParser()
    p.feed(html)
    return p.rows


def preview_cells(html):
    """返回 (商品,成分,换算结果) 三元组；空结果以空串表示。"""
    out = []
    for cells in preview_rows(html):
        if len(cells) < 6:
            continue
        result = cells[5]
        out.append((cells[0], cells[1], "" if result in ("—", "") else result))
    return out


def split_output(body):
    lines = [ln for ln in body.strip().splitlines()]
    return [ln.split(",") for ln in lines[1:]]


def expected_first_row_with_full_product():
    """大样例第 1 行的换算值：按该商品在 200 行之后的碳水标签收紧区间后求得。"""
    rows = parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
    iv = compatible_serving_interval([r for r in rows if r.product == "长表样饼"])
    lo, hi = per_100g_interval(rows[0], iv)
    return {p: consistent_rounding(lo, hi, p) for p in range(4)}


class TestPreviewUsesFullProductLabels:
    """预览只用这批商品全部标签算出的区间，哪怕标签排在第 200 行之后。"""

    def test_large_sample_layout(self):
        rows = parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
        assert len(rows) > PREVIEW_LIMIT + 1
        first = [r for r in rows if r.product == "长表样饼"][0]
        assert first.line_no <= PREVIEW_LIMIT  # 首行进入预览
        later = [r for r in rows if r.product == "长表样饼"][1:]
        assert all(r.line_no > PREVIEW_LIMIT for r in later)  # 其余标签都在预览之外

    def test_preview_first_row_reflects_later_labels(self, env):
        client, _ = env
        assert client.post("/load_sample/large").status_code == 302
        expected = expected_first_row_with_full_product()
        # 只按预览内的标签算，1 位小数会留空；按全部标签算则可以填出 8.0
        preview_only = compatible_serving_interval(
            [r for r in parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
             if r.product == "长表样饼" and r.line_no <= PREVIEW_LIMIT]
        )
        lo, hi = per_100g_interval(
            parse_label_csv(LARGE_CSV.decode("utf-8-sig"))[0], preview_only
        )
        assert consistent_rounding(lo, hi, 1) is None
        for p in range(4):
            cells = preview_cells(client.get(f"/?p={p}").get_data(as_text=True))
            assert cells[0] == (
                "长表样饼", "蛋白质",
                "" if expected[p] is None else _fmt(expected[p], p),
            )

    def test_preview_shows_only_first_200_rows_in_original_order(self, env):
        client, _ = env
        client.post("/load_sample/large")
        cells = preview_cells(client.get("/?p=1").get_data(as_text=True))
        assert len(cells) == PREVIEW_LIMIT
        rows = parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
        assert [c[0] for c in cells] == [r.product for r in rows[:PREVIEW_LIMIT]]
        # 第 201 行的同商品碳水标签不显示在预览里
        assert ("长表样饼", "碳水化合物") not in [(c[0], c[1]) for c in cells]

    def test_preview_only_touches_products_in_first_200_rows(self, env):
        client, db_path = env
        client.post("/load_sample/large")
        batch, rows = snapshot_active_batch(db_path)
        # 清掉缓存，模拟旧数据卷：预览取数应只为前 200 行里出现的商品补算
        con = sqlite3.connect(db_path)
        con.execute("DELETE FROM batch_product_intervals")
        con.commit()
        con.close()
        client.get("/?p=1")
        stored = load_stored_intervals(
            db_path, batch["id"], {"后段商品", "长表样饼"}
        )
        # 后段商品只出现在第 200 行之后，本次预览不为其取数
        assert set(stored) == {"长表样饼"}


def _fmt(x, p):
    from app.core import format_decimal

    return format_decimal(x, p)


class TestIntervalCache:
    def test_preview_persists_intervals_for_download_and_precision(self, env, monkeypatch):
        client, db_path = env
        client.post("/load_sample/large")
        # 清掉上传时写入的缓存，模拟旧数据卷：预览会补算并写回
        con = sqlite3.connect(db_path)
        con.execute("DELETE FROM batch_product_intervals")
        con.commit()
        con.close()
        client.get("/?p=1")
        batch, _ = snapshot_active_batch(db_path)
        stored = load_stored_intervals(db_path, batch["id"], {"长表样饼"})
        assert stored == {"长表样饼": expected_interval()}

        def boom(_rows):
            raise AssertionError("换精度时不应重新求解已有区间")

        monkeypatch.setattr(web, "compatible_serving_interval", boom)
        cells = preview_cells(client.get("/?p=2").get_data(as_text=True))
        assert len(cells) == PREVIEW_LIMIT

    def test_download_uses_stored_intervals_without_recompute(self, env, monkeypatch):
        client, db_path = env
        client.post("/load_sample/large")
        client.get("/?p=1")  # 预览先算好并缓存

        def boom(_rows):
            raise AssertionError("不应重新求解已有区间的商品")

        monkeypatch.setattr(web, "compatible_serving_interval", boom)
        r = client.get("/download?precision=2")
        assert r.status_code == 200
        lines = split_output(r.data.decode("utf-8-sig"))
        # 首行按全部标签的区间取数，2 位小数留空
        assert lines[0] == ["长表样饼", "蛋白质", ""]
        # 201 行的碳水标签也参与换算
        assert ["长表样饼", "碳水化合物", "70.00"] in lines

    def test_download_fills_missing_intervals_only(self, env, monkeypatch):
        client, db_path = env
        upload(client, VALID_CSV, "valid.csv")
        batch, rows = snapshot_active_batch(db_path)
        con = sqlite3.connect(db_path)
        con.execute(
            "DELETE FROM batch_product_intervals WHERE batch_id=? AND product=?",
            (batch["id"], "蛋白粉"),
        )
        con.commit()
        con.close()
        calls = []
        real = web.compatible_serving_interval

        def spy(rows_):
            calls.extend({r.product for r in rows_})
            return real(rows_)

        monkeypatch.setattr(web, "compatible_serving_interval", spy)
        r = client.get("/download?precision=1")
        assert r.status_code == 200
        assert calls == ["蛋白粉"]  # 只为缺区间的商品补算
        expected = expected_body(VALID_CSV.decode("utf-8-sig"), 1)
        assert r.data.decode("utf-8-sig") == expected

    def test_legacy_db_without_interval_table_gets_backfilled(self, env):
        """沿用旧 SQLite 数据卷：旧库无区间表/旧批无区间时，读取时补建补算。"""
        client, db_path = env
        client.post("/load_sample/large")
        con = sqlite3.connect(db_path)
        con.execute("DROP TABLE batch_product_intervals")
        con.commit()
        con.close()
        # 以同一数据卷重新启动（模拟容器重启/另一 Web 进程）
        app2 = create_app(db_path)
        app2.config.update(TESTING=True)
        with app2.test_client() as c2:
            assert c2.get("/").status_code == 200
            batch, _ = snapshot_active_batch(db_path)
            stored = load_stored_intervals(db_path, batch["id"], {"长表样饼"})
            assert stored == {"长表样饼": expected_interval()}
            assert c2.get("/download?precision=1").status_code == 200

    def test_concurrent_preview_and_download_same_intervals(self, env):
        client, _ = env
        client.post("/load_sample/large")
        errors, results = [], []

        def worker(fn):
            c = client.application.test_client()
            try:
                r = fn(c)
                results.append(r)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        app_client = client.application.test_client

        def preview(c):
            return c.get("/?p=3").status_code

        def download(c):
            return c.get("/download?precision=3").data

        threads = []
        for _ in range(4):
            threads.append(threading.Thread(target=worker, args=(preview,)))
            threads.append(threading.Thread(target=worker, args=(download,)))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert all(r == 200 for r in results if not isinstance(r, bytes))
        bodies = {r for r in results if isinstance(r, bytes)}
        assert len(bodies) == 1


def expected_interval():
    rows = parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
    return compatible_serving_interval([r for r in rows if r.product == "长表样饼"])


class TestExistingCsvFormatPreserved:
    def test_large_download_keeps_original_order_and_blank_rules(self, env):
        client, _ = env
        client.post("/load_sample/large")
        client.get("/?p=1")  # 先由预览写入区间缓存
        r = client.get("/download?precision=1")
        body = r.data.decode("utf-8-sig")
        rows = parse_label_csv(LARGE_CSV.decode("utf-8-sig"))
        lines = split_output(body)
        assert [ln[:2] for ln in lines] == [[r_.product, r_.component] for r_ in rows]
        # 同一批全部标签算出的结果，与逐行原序输出的格式一致
        expected = build_output_csv(rows, compute_outputs(rows, 1)[1], 1)
        assert body == expected
        assert lines[-1] == ["后段商品", "蛋白质", "20.0"]


class TestRejectedReplacementKeepsBatch:
    def test_large_then_invalid_keeps_large_serving(self, env):
        client, _ = env
        client.post("/load_sample/large")
        client.get("/?p=1")
        before = client.get("/download?precision=1").data
        r = client.post("/load_sample/invalid")
        assert r.status_code == 400
        assert client.get("/download?precision=1").data == before
