"""한전 장기 이력 특징: 달력 처리, 충전소 연결, 값 조회를 합성 데이터로 확인한다.

Run: python -m tests.test_kepco
"""
import io
import zipfile

import numpy as np
import pandas as pd

from wattup_ml import kepco


def synthetic_csv():
    rows = ["본부,사업소,충전소명,충전기,충전기ID,주소,충전기구분,충전용량,충전량,충전시간,충전분,충전종료일자,충전시작시각,충전종료시각"]
    start = pd.Timestamp("2025-01-06 00:00")                # 월요일
    for day in range(70):
        for hour in (9, 19):                                   # 매일 아침·저녁 한 번씩, 저녁은 두 대 모두
            s = start + pd.Timedelta(days=day, hours=hour)
            e = s + pd.Timedelta(minutes=50)
            rows.append(f"대구,남대구,남대구지사,급속01,1001,대구광역시 달성군 화원읍 비슬로509길 26,급속,50,30,0,50,"
                        f"{e:%Y-%m-%d},{s:%Y-%m-%d %H:%M:%S},{e:%Y-%m-%d %H:%M:%S}")
            if hour == 19:
                rows.append(f"대구,남대구,남대구지사,급속02,1002,대구광역시 달성군 화원읍 비슬로509길 26,급속,50,30,0,50,"
                            f"{e:%Y-%m-%d},{s:%Y-%m-%d %H:%M:%S},{e:%Y-%m-%d %H:%M:%S}")
        s = start + pd.Timedelta(days=day, hours=3)            # 경북 주소: 제외되어야 한다
        rows.append(f"대구,구미,구미지사,급속01,2001,경상북도 구미시 송정대로 1,급속,50,30,0,50,"
                    f"{s:%Y-%m-%d},{s:%Y-%m-%d %H:%M:%S},{s + pd.Timedelta(minutes=30):%Y-%m-%d %H:%M:%S}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.csv", "\n".join(rows).encode("cp949"))
    return buf.getvalue()


def main(tmp="/tmp/kepco_test_input.zip"):
    open(tmp, "wb").write(synthetic_csv())
    sessions, audit = kepco.load_sessions([tmp])
    assert audit["rows_kept"] == 70 * 3, audit                  # 경북 70건 제외
    master = [{"충전소 아이디": "60", "충전소명": "남대구지사", "충전소주소": "대구광역시 달성군 화원읍 비슬로509길 26"}]
    keco = {"KP000060": ("남대구지사", "대구광역시 달성군 화원읍 비슬로509길 26")}
    sessions, how = kepco.match_stations(sessions, master, keco)
    assert sessions["statId"].eq("KP000060").all() and how == {"master_name": 1}, how

    doc = kepco.build(sessions, holidays_=set())
    idx = np.array(doc["curves"]["DC_COMBO"]["index"])
    assert idx[0 * 24 + 19] > idx[0 * 24 + 9] > idx[0 * 24 + 3]    # 월 19시 > 9시 > 3시(세션 없음)
    full = doc["stations"]["KP000060"]["DC_COMBO"]["full"]
    occ = doc["stations"]["KP000060"]["DC_COMBO"]["occ"]
    assert full[19] > full[9] and occ[19] > occ[9], (full[9], full[19])

    hist = kepco.KepcoHistory(doc | {"holidays": ["2025-03-03"]})
    anchors = np.array(["2025-03-03T18:30", "2025-03-04T18:30"], "datetime64[m]")   # 3/3 대체공휴일, 3/4 화요일
    hows = kepco.hour_of_week(anchors, hist.holidays)
    assert hows.tolist() == [6 * 24 + 18, 1 * 24 + 18], hows
    v = hist.values(["KP000060", "ME000001"], ["DC_COMBO", "DC_COMBO"], anchors, [30, 30])
    assert np.isfinite(v[0]).all() and np.isnan(v[1, 2]) and v[1, 4] == 0, v
    print("KEPCO_OK", {"sessions": len(sessions), "stations": list(doc["stations"])})


if __name__ == "__main__":
    main()
