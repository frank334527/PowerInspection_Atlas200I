from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DB_PATH = ROOT / "results" / "power_inspection.db"
VALID_PROCESSING_STATUSES = {"待处理", "已处理", "无需处理"}


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_json_config(filename: str) -> dict[str, Any]:
    path = CONFIG_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def ensure_columns(conn: sqlite3.Connection, table_name: str, columns: dict[str, str]) -> None:
    existing = table_columns(conn, table_name)
    for column_name, ddl in columns.items():
        if column_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl}")


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_code TEXT NOT NULL UNIQUE,
                asset_name TEXT NOT NULL,
                device_type TEXT NOT NULL,
                location TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT '在运',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inspection_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_time TEXT NOT NULL,
                image TEXT NOT NULL,
                result_image TEXT NOT NULL,
                asset_id INTEGER,
                device_type TEXT NOT NULL,
                fault_type TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0,
                risk_level TEXT DEFAULT '',
                advice TEXT DEFAULT '',
                action_priority TEXT DEFAULT '',
                simulated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (asset_id) REFERENCES assets(id)
            );

            CREATE TABLE IF NOT EXISTS defect_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_record_id INTEGER NOT NULL,
                asset_id INTEGER,
                defect_type TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0,
                risk_level TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open',
                detected_at TEXT NOT NULL,
                image TEXT NOT NULL,
                result_image TEXT NOT NULL,
                advice TEXT DEFAULT '',
                action_priority TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (inspection_record_id) REFERENCES inspection_records(id),
                FOREIGN KEY (asset_id) REFERENCES assets(id)
            );

            CREATE TABLE IF NOT EXISTS work_orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_no TEXT NOT NULL UNIQUE,
                defect_id INTEGER NOT NULL,
                inspection_record_id INTEGER NOT NULL,
                asset_id INTEGER,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                priority TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT '待处理',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (defect_id) REFERENCES defect_records(id),
                FOREIGN KEY (inspection_record_id) REFERENCES inspection_records(id),
                FOREIGN KEY (asset_id) REFERENCES assets(id)
            );

            CREATE TABLE IF NOT EXISTS environment_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_record_id INTEGER NOT NULL,
                record_time TEXT NOT NULL,
                temperature TEXT DEFAULT '',
                humidity TEXT DEFAULT '',
                wind_speed TEXT DEFAULT '',
                smoke_status TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (inspection_record_id) REFERENCES inspection_records(id)
            );

            CREATE TABLE IF NOT EXISTS device_type_dict (
                raw_label TEXT PRIMARY KEY,
                name_cn TEXT NOT NULL,
                category TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fault_type_dict (
                raw_label TEXT PRIMARY KEY,
                name_cn TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                risk_color TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS device_fault_map (
                device_raw_label TEXT NOT NULL,
                fault_raw_label TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (device_raw_label, fault_raw_label),
                FOREIGN KEY (device_raw_label) REFERENCES device_type_dict(raw_label),
                FOREIGN KEY (fault_raw_label) REFERENCES fault_type_dict(raw_label)
            );
            """
        )
        ensure_columns(
            conn,
            "assets",
            {
                "device_raw_label": "TEXT DEFAULT ''",
                "device_name_cn": "TEXT DEFAULT ''",
                "device_category": "TEXT DEFAULT ''",
                "line_name": "TEXT DEFAULT ''",
                "tower_no": "TEXT DEFAULT ''",
            },
        )
        ensure_columns(
            conn,
            "inspection_records",
            {
                "device_raw_label": "TEXT DEFAULT ''",
                "device_name_cn": "TEXT DEFAULT ''",
                "device_category": "TEXT DEFAULT ''",
                "fault_raw_label": "TEXT DEFAULT ''",
                "fault_name_cn": "TEXT DEFAULT ''",
                "risk_color": "TEXT DEFAULT ''",
                "review_status": "TEXT DEFAULT '待复核'",
                "line_name": "TEXT DEFAULT ''",
                "tower_no": "TEXT DEFAULT ''",
                "image_source": "TEXT DEFAULT ''",
                "advice_summary": "TEXT DEFAULT ''",
                "generated_report": "TEXT DEFAULT ''",
                "suggested_deadline": "TEXT DEFAULT ''",
                "work_order_priority": "TEXT DEFAULT ''",
                "processing_status": "TEXT DEFAULT ''",
            },
        )
        ensure_columns(
            conn,
            "defect_records",
            {
                "device_raw_label": "TEXT DEFAULT ''",
                "device_name_cn": "TEXT DEFAULT ''",
                "device_category": "TEXT DEFAULT ''",
                "fault_raw_label": "TEXT DEFAULT ''",
                "fault_name_cn": "TEXT DEFAULT ''",
                "risk_color": "TEXT DEFAULT ''",
                "line_name": "TEXT DEFAULT ''",
                "tower_no": "TEXT DEFAULT ''",
                "image_source": "TEXT DEFAULT ''",
                "advice_summary": "TEXT DEFAULT ''",
                "generated_report": "TEXT DEFAULT ''",
                "suggested_deadline": "TEXT DEFAULT ''",
                "work_order_priority": "TEXT DEFAULT ''",
            },
        )
        conn.execute(
            """
            UPDATE inspection_records
            SET processing_status = CASE
                WHEN risk_level = '正常' THEN '无需处理'
                ELSE '待处理'
            END
            WHERE processing_status IS NULL OR processing_status = ''
            """
        )
    init_device_type_dict()
    init_fault_type_dict()
    init_device_fault_map()


def init_device_type_dict() -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    device_types = load_json_config("device_types.json")
    with get_connection() as conn:
        for raw_label, item in device_types.items():
            conn.execute(
                """
                INSERT INTO device_type_dict (raw_label, name_cn, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(raw_label) DO UPDATE SET
                    name_cn = excluded.name_cn,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (raw_label, item["name_cn"], item["category"], now),
            )


def init_fault_type_dict() -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fault_types = load_json_config("fault_types.json")
    with get_connection() as conn:
        for raw_label, item in fault_types.items():
            conn.execute(
                """
                INSERT INTO fault_type_dict (raw_label, name_cn, risk_level, risk_color, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(raw_label) DO UPDATE SET
                    name_cn = excluded.name_cn,
                    risk_level = excluded.risk_level,
                    risk_color = excluded.risk_color,
                    updated_at = excluded.updated_at
                """,
                (raw_label, item["name_cn"], item["risk_level"], item["risk_color"], now),
            )


def init_device_fault_map() -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mapping = load_json_config("device_fault_map.json")
    with get_connection() as conn:
        conn.execute("DELETE FROM device_fault_map")
        for device_raw_label, fault_labels in mapping.items():
            for fault_raw_label in fault_labels:
                conn.execute(
                    """
                    INSERT INTO device_fault_map (device_raw_label, fault_raw_label, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (device_raw_label, fault_raw_label, now),
                )


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def fetch_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with get_connection() as conn:
        return [row_to_dict(row) for row in conn.execute(sql, params).fetchall()]


def fetch_one(sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(sql, params).fetchone()
        return row_to_dict(row) if row else None


def normalize_confidence(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def normalize_bool(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    return 1 if str(value).lower() in {"1", "true", "yes", "y"} else 0


def text_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def default_processing_status(risk_level: Any) -> str:
    return "无需处理" if str(risk_level or "") == "正常" else "待处理"


def normalize_processing_status(status: Any, risk_level: Any = "") -> str:
    status_text = str(status or "").strip()
    if status_text in VALID_PROCESSING_STATUSES:
        return status_text
    return default_processing_status(risk_level)


def get_or_create_asset(conn: sqlite3.Connection, record: dict[str, Any], now: str) -> int:
    device_raw_label = str(record.get("device_raw_label") or record.get("device_type") or "unknown")
    device_name_cn = str(record.get("device_name_cn") or record.get("device_type") or "未知设备")
    device_category = str(record.get("device_category") or "")
    line_name = str(record.get("line_name") or "示范线路")
    tower_no = str(record.get("tower_no") or "T001")
    asset_code = str(record.get("asset_code") or f"{line_name}-{tower_no}-{device_raw_label}")

    row = conn.execute("SELECT id FROM assets WHERE asset_code = ?", (asset_code,)).fetchone()
    if row:
        conn.execute(
            """
            UPDATE assets
            SET asset_name = ?, device_type = ?, device_raw_label = ?, device_name_cn = ?,
                device_category = ?, line_name = ?, tower_no = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                device_name_cn,
                device_raw_label,
                device_raw_label,
                device_name_cn,
                device_category,
                line_name,
                tower_no,
                now,
                row["id"],
            ),
        )
        return int(row["id"])

    cursor = conn.execute(
        """
        INSERT INTO assets (
            asset_code, asset_name, device_type, device_raw_label, device_name_cn,
            device_category, line_name, tower_no, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            asset_code,
            device_name_cn,
            device_raw_label,
            device_raw_label,
            device_name_cn,
            device_category,
            line_name,
            tower_no,
            now,
            now,
        ),
    )
    return int(cursor.lastrowid)


def save_inspection_result(record: dict[str, Any]) -> dict[str, int | None]:
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record_time = record.get("time") or now
    device_raw_label = str(record.get("device_raw_label") or record.get("device_type") or "unknown")
    device_name_cn = str(record.get("device_name_cn") or record.get("device_type") or "未知设备")
    fault_raw_label = str(record.get("fault_raw_label") or record.get("fault_type") or "pending_review")
    fault_name_cn = str(record.get("fault_name_cn") or record.get("fault_type") or "待模型确认")
    processing_status = normalize_processing_status(record.get("processing_status"), record.get("risk_level"))

    with get_connection() as conn:
        asset_id = get_or_create_asset(conn, record, now)
        cursor = conn.execute(
            """
            INSERT INTO inspection_records (
                record_time, image, result_image, asset_id, device_type, fault_type,
                device_raw_label, device_name_cn, device_category, fault_raw_label,
                fault_name_cn, confidence, risk_level, risk_color, advice,
                action_priority, review_status, line_name, tower_no, image_source, advice_summary,
                generated_report, suggested_deadline, work_order_priority, processing_status, simulated, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_time,
                record.get("image", ""),
                record.get("result_image", ""),
                asset_id,
                device_raw_label,
                fault_raw_label,
                device_raw_label,
                device_name_cn,
                record.get("device_category", ""),
                fault_raw_label,
                fault_name_cn,
                normalize_confidence(record.get("confidence")),
                record.get("risk_level", ""),
                record.get("risk_color", ""),
                record.get("advice", ""),
                record.get("action_priority", ""),
                record.get("review_status", "待复核"),
                record.get("line_name", ""),
                record.get("tower_no", ""),
                record.get("image_source", ""),
                text_value(record.get("advice_summary", "")),
                text_value(record.get("generated_report", "")),
                text_value(record.get("suggested_deadline", "")),
                text_value(record.get("work_order_priority", "")),
                processing_status,
                normalize_bool(record.get("simulated")),
                now,
            ),
        )
        inspection_record_id = int(cursor.lastrowid)

        defect_id = None
        if fault_raw_label and fault_raw_label.lower() != "good":
            cursor = conn.execute(
                """
                INSERT INTO defect_records (
                    inspection_record_id, asset_id, defect_type, device_raw_label,
                    device_name_cn, device_category, fault_raw_label, fault_name_cn,
                    confidence, risk_level, risk_color, detected_at, line_name,
                    tower_no, image_source, image, result_image, advice, action_priority,
                    advice_summary, generated_report, suggested_deadline,
                    work_order_priority, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_record_id,
                    asset_id,
                    fault_raw_label,
                    device_raw_label,
                    device_name_cn,
                    record.get("device_category", ""),
                    fault_raw_label,
                    fault_name_cn,
                    normalize_confidence(record.get("confidence")),
                    record.get("risk_level", ""),
                    record.get("risk_color", ""),
                    record_time,
                    record.get("line_name", ""),
                    record.get("tower_no", ""),
                    record.get("image_source", ""),
                    record.get("image", ""),
                    record.get("result_image", ""),
                    record.get("advice", ""),
                    record.get("action_priority", ""),
                    text_value(record.get("advice_summary", "")),
                    text_value(record.get("generated_report", "")),
                    text_value(record.get("suggested_deadline", "")),
                    text_value(record.get("work_order_priority", "")),
                    now,
                ),
            )
            defect_id = int(cursor.lastrowid)

        return {
            "asset_id": asset_id,
            "inspection_record_id": inspection_record_id,
            "defect_id": defect_id,
        }


def list_inspection_records(limit: int = 100) -> list[dict[str, Any]]:
    return fetch_all(
        """
        SELECT
            ir.*,
            a.asset_code,
            a.asset_name,
            er.temperature,
            er.humidity,
            er.wind_speed,
            er.smoke_status
        FROM inspection_records ir
        LEFT JOIN assets a ON ir.asset_id = a.id
        LEFT JOIN environment_records er ON er.inspection_record_id = ir.id
        ORDER BY ir.record_time DESC, ir.id DESC
        LIMIT ?
        """,
        (limit,),
    )


def get_inspection_record(record_id: int) -> dict[str, Any] | None:
    rows = fetch_all(
        """
        SELECT
            ir.*,
            a.asset_code,
            a.asset_name
        FROM inspection_records ir
        LEFT JOIN assets a ON ir.asset_id = a.id
        WHERE ir.id = ?
        LIMIT 1
        """,
        (record_id,),
    )
    return rows[0] if rows else None


def update_inspection_record_status(record_id: int, processing_status: str) -> dict[str, Any] | None:
    if processing_status not in VALID_PROCESSING_STATUSES:
        raise ValueError("处理状态只能是：待处理、已处理、无需处理")
    init_db()
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE inspection_records SET processing_status = ? WHERE id = ?",
            (processing_status, record_id),
        )
        if cursor.rowcount == 0:
            return None
    return get_inspection_record(record_id)


def delete_inspection_record(record_id: int) -> bool:
    init_db()
    with get_connection() as conn:
        defect_rows = conn.execute(
            "SELECT id FROM defect_records WHERE inspection_record_id = ?",
            (record_id,),
        ).fetchall()
        defect_ids = [int(row["id"]) for row in defect_rows]
        if defect_ids:
            placeholders = ",".join("?" for _ in defect_ids)
            conn.execute(f"DELETE FROM work_orders WHERE defect_id IN ({placeholders})", tuple(defect_ids))
        conn.execute("DELETE FROM defect_records WHERE inspection_record_id = ?", (record_id,))
        conn.execute("DELETE FROM environment_records WHERE inspection_record_id = ?", (record_id,))
        cursor = conn.execute("DELETE FROM inspection_records WHERE id = ?", (record_id,))
        return cursor.rowcount > 0


def delete_inspection_records(record_ids: list[int]) -> int:
    deleted = 0
    for record_id in record_ids:
        if delete_inspection_record(record_id):
            deleted += 1
    return deleted


def list_assets() -> list[dict[str, Any]]:
    return fetch_all("SELECT * FROM assets ORDER BY id DESC")


def list_work_orders() -> list[dict[str, Any]]:
    return fetch_all(
        """
        SELECT
            wo.*,
            a.asset_code,
            a.asset_name,
            d.device_name_cn,
            d.fault_name_cn,
            d.risk_level,
            d.detected_at,
            d.line_name,
            d.tower_no
        FROM work_orders wo
        LEFT JOIN assets a ON wo.asset_id = a.id
        LEFT JOIN defect_records d ON wo.defect_id = d.id
        ORDER BY wo.created_at DESC, wo.id DESC
        """
    )


def get_dashboard_stats() -> dict[str, Any]:
    init_db()
    today = datetime.now().strftime("%Y-%m-%d")
    with get_connection() as conn:
        today_count = conn.execute(
            "SELECT COUNT(*) FROM inspection_records WHERE record_time LIKE ?",
            (f"{today}%",),
        ).fetchone()[0]
        total_count = conn.execute("SELECT COUNT(*) FROM inspection_records").fetchone()[0]
        defect_count = conn.execute("SELECT COUNT(*) FROM defect_records").fetchone()[0]
        high_risk_count = conn.execute(
            "SELECT COUNT(*) FROM inspection_records WHERE risk_level = '高风险'"
        ).fetchone()[0]
        pending_record_count = conn.execute(
            "SELECT COUNT(*) FROM inspection_records WHERE processing_status = '待处理'"
        ).fetchone()[0]
        avg_confidence = conn.execute(
            "SELECT COALESCE(AVG(confidence), 0) FROM inspection_records"
        ).fetchone()[0]
        risk_distribution = [
            {"name": row["risk_level"] or "未知", "value": row["value"]}
            for row in conn.execute(
                """
                SELECT risk_level, COUNT(*) AS value
                FROM inspection_records
                GROUP BY risk_level
                ORDER BY value DESC
                """
            ).fetchall()
        ]
        fault_distribution = [
            {"name": row["fault_name_cn"] or row["fault_type"] or "未知", "value": row["value"]}
            for row in conn.execute(
                """
                SELECT fault_name_cn, fault_type, COUNT(*) AS value
                FROM inspection_records
                GROUP BY fault_name_cn, fault_type
                ORDER BY value DESC
                """
            ).fetchall()
        ]
        recent_alerts = [
            row_to_dict(row)
            for row in conn.execute(
                """
                SELECT
                    id, record_time, line_name, tower_no, device_name_cn,
                    fault_name_cn, confidence, risk_level, review_status,
                    result_image, advice_summary
                FROM inspection_records
                WHERE risk_level IN ('中风险', '高风险')
                ORDER BY record_time DESC, id DESC
                LIMIT 10
                """
            ).fetchall()
        ]

    return {
        "today_count": int(today_count),
        "total_count": int(total_count),
        "defect_count": int(defect_count),
        "high_risk_count": int(high_risk_count),
        "pending_record_count": int(pending_record_count),
        "pending_work_order_count": int(pending_record_count),
        "avg_confidence": round(float(avg_confidence or 0), 3),
        "risk_distribution": risk_distribution,
        "fault_distribution": fault_distribution,
        "recent_alerts": recent_alerts,
    }


def create_work_order_from_defect(defect_id: int | None = None) -> dict[str, Any] | None:
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        if defect_id is None:
            defect = conn.execute(
                """
                SELECT d.*, ir.record_time
                FROM defect_records d
                LEFT JOIN inspection_records ir ON d.inspection_record_id = ir.id
                WHERE d.status = 'open'
                  AND d.risk_level IN ('中风险', '高风险')
                ORDER BY d.detected_at DESC, d.id DESC
                LIMIT 1
                """
            ).fetchone()
        else:
            defect = conn.execute(
                """
                SELECT d.*, ir.record_time
                FROM defect_records d
                LEFT JOIN inspection_records ir ON d.inspection_record_id = ir.id
                WHERE d.id = ?
                """,
                (defect_id,),
            ).fetchone()
        if defect is None:
            return None

        existing = conn.execute("SELECT * FROM work_orders WHERE defect_id = ?", (defect["id"],)).fetchone()
        if existing:
            return row_to_dict(existing)

        line_name = defect["line_name"] or "未知线路"
        tower_no = defect["tower_no"] or "未知杆塔"
        device_name = defect["device_name_cn"] or defect["device_raw_label"] or "未知设备"
        fault_name = defect["fault_name_cn"] or defect["fault_raw_label"] or defect["defect_type"]
        risk_level = defect["risk_level"] or "未知"
        title = f"【{risk_level}】{line_name}-{tower_no}-{device_name}-{fault_name}"
        description = "\n".join(
            [
                f"设备名称：{device_name}",
                f"故障状态：{fault_name}",
                f"风险等级：{risk_level}",
                f"维修建议：{defect['generated_report'] or defect['advice'] or '请人工复核并处理。'}",
                f"检测图片路径：{defect['result_image'] or defect['image']}",
                f"检测时间：{defect['record_time'] or defect['detected_at']}",
            ]
        )
        order_no = f"WO-{datetime.now().strftime('%Y%m%d%H%M%S')}-{int(defect['id']):04d}"
        cursor = conn.execute(
            """
            INSERT INTO work_orders (
                order_no, defect_id, inspection_record_id, asset_id, title,
                description, priority, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_no,
                defect["id"],
                defect["inspection_record_id"],
                defect["asset_id"],
                title,
                description,
                defect["action_priority"] or risk_level,
                now,
                now,
            ),
        )
        conn.execute("UPDATE defect_records SET status = 'work_order_created' WHERE id = ?", (defect["id"],))
        row = conn.execute("SELECT * FROM work_orders WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return row_to_dict(row)
