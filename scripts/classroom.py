#!/usr/bin/env python3
"""取北邮当天的空教室，存成网页 /classroom 用的 JSON。

运行在服务器上（deploy 用户的定时任务），只用 Python 标准库和 openssl。
账号密码放在服务器的 ~/classroom.env，不进仓库：
    JW_USERNAME=学号
    JW_PASSWORD=教务密码

用法：python3 classroom.py /var/www/data/classroom.json
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://jwglweixin.bupt.edu.cn/bjyddx/"
AES_KEY = b"qzkj1kjghd=876&*"  # 教务网页前端里公开的固定值，不是密码
CAMPUSES = [("01", "西土城"), ("04", "沙河")]
BEIJING = timezone(timedelta(hours=8))

HOME = os.path.expanduser("~")
ENV_FILE = os.path.join(HOME, "classroom.env")
TOKEN_FILE = os.path.join(HOME, ".classroom.token")
# 密码被拒后记下当时的 classroom.env 修改时间；文件没换过就不再登录，免得把账号试锁
REJECTED_FILE = os.path.join(HOME, ".classroom.rejected")


def request(path, data=None, token=None):
    """连不上时重试；服务器有回应（包括报错）就直接返回。"""
    headers = {"token": token} if token else {}
    for attempt in range(4):
        try:
            req = urllib.request.Request(API + path, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.read().decode("utf-8", "replace")
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def login():
    stamp = str(os.stat(ENV_FILE).st_mtime_ns)
    if read(REJECTED_FILE) == stamp:
        sys.exit("上次密码被拒，classroom.env 没有更新，不再登录")

    with open(ENV_FILE, encoding="utf-8") as f:
        env = dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)

    # 和教务网页一致：AES-ECB 加密后再做一次 base64
    cipher = subprocess.run(
        ["openssl", "enc", "-aes-128-ecb", "-K", AES_KEY.hex(), "-base64", "-A"],
        input=json.dumps(env["JW_PASSWORD"], ensure_ascii=False).encode(),
        capture_output=True,
        check=True,
    ).stdout.strip()
    form = {
        "userNo": env["JW_USERNAME"],
        "pwd": base64.b64encode(cipher).decode(),
        "encode": "1",
        "captchaData": "",
        "codeVal": "",
    }
    result = json.loads(request("login", urllib.parse.urlencode(form).encode()))
    if result.get("code") != "1":
        write_private(REJECTED_FILE, stamp)
        sys.exit("登录失败：%s" % result.get("Msg"))
    token = result["data"]["token"]
    write_private(TOKEN_FILE, token)
    return token


def query(campus_id, token):
    """返回 14 节课的列表；登录状态失效或返回异常时返回 None。"""
    try:
        result = json.loads(request("todayClassrooms?campusId=" + campus_id, token=token))
    except ValueError:
        return None
    rows = result.get("data")
    if result.get("code") != "1" or not isinstance(rows, list) or not rows:
        return None
    if not all(isinstance(r.get("CLASSROOMS") or "", str) for r in rows):
        return None
    return rows


def parse(rows):
    """[{NODENAME: '1', CLASSROOMS: '2-201(180),...'}] -> 按教学楼分组，每间教室列出空闲的节次。"""
    rooms = {}
    for row in rows:
        for item in (row.get("CLASSROOMS") or "").split(","):
            m = re.fullmatch(r"(.+?)-(.+)\((\d+)\)", item.strip())
            if not m:
                continue
            building = "教" + m[1] if m[1].isdigit() else m[1]
            room = rooms.setdefault((building, m[2]), {"name": m[2], "seats": int(m[3]), "free": set()})
            room["free"].add(int(row["NODENAME"]))
    buildings = {}
    for (building, _), room in sorted(rooms.items()):
        buildings.setdefault(building, []).append({**room, "free": sorted(room["free"])})
    return [{"name": name, "rooms": items} for name, items in buildings.items()]


def main():
    out = sys.argv[1]
    token = read(TOKEN_FILE)
    fresh = not token
    if fresh:
        token = login()

    campuses = []
    for campus_id, name in CAMPUSES:
        rows = query(campus_id, token)
        if rows is None and not fresh:  # 登录状态可能过期了，重新登录一次
            token, fresh = login(), True
            rows = query(campus_id, token)
        if rows is None:
            sys.exit("%s 没有取到数据，保留上一份" % name)
        campuses.append({"name": name, "buildings": parse(rows)})

    now = datetime.now(BEIJING)
    data = {"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M"), "campuses": campuses}
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, out)  # 写完整了再替换，网页不会读到半个文件
    print(now.strftime("%m-%d %H:%M"), "已更新", sum(len(b["rooms"]) for c in campuses for b in c["buildings"]), "间教室")


if __name__ == "__main__":
    main()
