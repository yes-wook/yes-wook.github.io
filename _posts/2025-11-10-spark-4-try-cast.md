---
categories: ["실무 사례"]
title: "CAST가 터졌다! Spark 4.0 업그레이드 시 생길 수 있는 문제와 해결법"
subtitle: "CAST 동작 변화와 TRY_CAST 대응"
tags: [Apache Spark, Spark 4.0, Databricks, Data Quality]
comments: true
redirect_from:
  - /spark-4-try-cast/
---

## 잘 돌던 배치가 왜 실패할까?

일 배치에서 문자열을 TIMESTAMP로 변환한다고 가정해 보겠습니다. 입력에 빈 문자열이 섞여 있으면 Spark 4.0으로 업그레이드한 뒤 다음 오류가 발생할 수 있습니다.

```text
The value '' of the type "STRING" cannot be cast to "TIMESTAMP" because it is malformed.
Correct the value as per the syntax, or change its target type.
Use `try_cast` to tolerate malformed input and return NULL instead.
```

## 먼저 ANSI 모드를 확인합니다

Spark 4.0부터 ANSI 모드가 기본으로 활성화됩니다. 같은 입력이라도 ANSI 모드가 꺼져 있으면 빈 문자열을 TIMESTAMP로 변환할 때 NULL이 반환되고, 켜져 있으면 오류가 발생합니다. 런타임 설정에 따라 동작이 달라질 수 있으니 버전과 함께 `spark.sql.ansi.enabled` 값을 확인하는 게 좋습니다.

## 빈 값과 잘못된 날짜를 구분하기

빈 문자열을 결측값으로 처리하되 잘못된 날짜는 오류로 남기려면 먼저 빈 값만 NULL로 바꿀 수 있습니다.

```sql
SELECT CAST(NULLIF(TRIM(raw_time), '') AS TIMESTAMP) AS event_time
FROM events;
```

잘못된 날짜도 NULL로 허용할 수 있다면 `TRY_CAST`를 사용할 수 있습니다. 이때 변환에 실패한 건수를 따로 세면 입력 품질이 달라졌을 때 알아차리기 쉽습니다.

```sql
SELECT COUNT(*) AS invalid_count
FROM events
WHERE NULLIF(TRIM(raw_time), '') IS NOT NULL
  AND TRY_CAST(raw_time AS TIMESTAMP) IS NULL;
```

## 어떤 값을 버려도 되는가?

예를 들어 주문 시각으로 일별 매출을 집계한다면 날짜 변환에 실패한 행은 날짜별 집계에서 빠질 수 있습니다. 배치는 성공해도 합계가 어긋나는 겁니다. 반대로 선택 입력인 메모의 수정 시각이라면 NULL로 두고 원문을 보관해도 충분할 수 있습니다.

| 입력 예시 | 빈 값만 허용하는 CAST | TRY_CAST | 확인할 내용 |
|---|---|---|---|
| `2025-01-15 09:00:00` | 정상 변환 | 정상 변환 | 기대한 시각으로 읽히는가 |
| 공백 | NULL | NULL | 비어 있어도 되는 필드인가 |
| `2025-02-30` | ANSI 모드에서 오류 | NULL | 원본 값을 따로 확인할 수 있는가 |

저라면 업그레이드 전에 같은 샘플로 기존 결과와 새 결과를 비교합니다. 특히 **입력부터 NULL인 행**, **비어 있는 문자열**, **값은 있지만 변환에 실패한 행**을 분리합니다. 이 셋을 한꺼번에 NULL 비율로 보면 어느 단계에서 문제가 생겼는지 찾기가 어렵습니다.

[Databricks ANSI_MODE 문서](https://docs.databricks.com/aws/en/sql/language-manual/parameters/ansi_mode)
