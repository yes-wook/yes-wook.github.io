---
layout: post
title: "AWS 내부망 연결 개념 정리 — VIF, VGW, DXGW로 VPC와 사내망 잇기"
subtitle: "Direct Connect 기본 구조부터 슈퍼넷 광고로 VPC 사이에 경로가 생기는 경우까지"
description: "Direct Connect로 VPC와 온프레미스를 연결할 때 VIF·VGW·DXGW의 역할과 슈퍼넷 광고로 VPC 간 통신이 가능해지는 조건을 살펴봅니다."
date: 2026-12-07 00:00:00 +0900
categories: ["개념 노트"]
tags: [AWS, Direct Connect, Networking, VPC]
comments: true
---

## 라우트 테이블에 경로만 추가하면 연결될까?

새 VPC에서 사내 서비스로 요청을 보내려고 합니다. 서브넷 라우트 테이블에 목적지 대역을 추가하면 끝일까요? 이미 회선과 양방향 경로가 준비돼 있다면 그 한 줄이 마지막 단계일 수 있습니다. 어디까지 준비돼 있어야 하는지 차례로 살펴보겠습니다.

이 구조를 들여다보면서 제가 가장 신기했던 건 따로 있었습니다. **사내망에 연결하려고 VPC마다 VGW를 붙였는데, VPC 피어링 없이도 두 VPC가 서로 통신할 수 있는 경우가 있다는 겁니다.** 글 후반부에서 같은 그림에 광고 경로 하나만 바꿔 보겠습니다.

아래 주소와 경로는 설명을 위한 가상 예시입니다.

이 글에서는 AWS의 VPC를 **내부망**, 회사의 온프레미스 네트워크를 **사내망**이라고 부르겠습니다. 내부망과 사내망을 잇는 방법에는 인터넷 위에 암호화 터널을 만드는 Site-to-Site VPN과 전용 회선을 쓰는 Direct Connect가 있습니다. 여기서는 Direct Connect를 예로 들겠습니다.

## 전체 그림 먼저

```text
[사내망]                    [DX location]                [AWS]

사내 라우터 ── Connection ──┐
(사내 대역 광고)             │
                (전용 회선) │
                            └─ Private VIF ── DXGW ──┬── VGW-A ── VPC-A (10.42.8.0/24)
                              (VLAN + BGP)            └── VGW-B ── VPC-B (10.42.9.0/24)
```

왼쪽에서 오른쪽으로 읽으면 **회선 → 회선 위의 논리 통로 → AWS 쪽 관문** 순서입니다. 하나씩 보겠습니다.

## 1) Connection과 VIF: 회선과 그 위의 통로

**Connection**은 사내 라우터와 AWS Direct Connect location 사이의 물리 회선입니다. 직접 회선을 받는 dedicated connection과, 파트너가 회선 일부를 나눠 주는 hosted connection이 있습니다.

회선만 있다고 바로 통신이 되지는 않습니다. 회선 위에 **VIF(Virtual Interface)**를 만들어야 합니다. VIF는 VLAN 태그로 나눈 논리 통로이고 VIF마다 사내 라우터와 AWS 사이에 BGP 세션이 열립니다. 회선 하나에 VIF를 여러 개 만들 수 있으니, 도로 하나에 차선을 여러 개 그은 것으로 이해하면 편합니다.

VIF는 뒤에 무엇이 붙느냐에 따라 세 종류로 나뉩니다. [VIF 문서](https://docs.aws.amazon.com/directconnect/latest/UserGuide/WorkingWithVirtualInterfaces.html)

| VIF 종류    | 접근 대상                    | 뒤에 붙는 것           |
| ----------- | ---------------------------- | ---------------------- |
| Private VIF | VPC의 private IP             | VGW, 또는 DXGW         |
| Transit VIF | Transit Gateway에 연결된 VPC | DXGW(TGW와 연결됨)     |
| Public VIF  | S3 같은 AWS 퍼블릭 서비스    | 없음(public IP로 접근) |

사내망과 VPC를 private IP로 잇는 경우라면 Private VIF나 Transit VIF를 보게 됩니다. 이 글에서는 Private VIF를 기준으로 합니다.

## 2) VGW와 DXGW: AWS 쪽 관문

### VGW는 VPC 하나에 붙습니다

**VGW(Virtual Private Gateway)**는 VPC에 붙이는 관문입니다. 하나의 VGW는 VPC 하나에만 연결됩니다. VPC 라우트 테이블에서 `→ vgw-...`로 적힌 경로는 "이 대역은 VGW를 통해 VPC 밖으로 보낸다"는 뜻입니다.

라우트 테이블에서 **route propagation**을 켜면, VGW가 BGP로 받은 경로가 라우트 테이블에 자동으로 들어갑니다. 직접 입력한 경로와 달리 콘솔에서 Propagated 항목이 `Yes`로 표시됩니다. [Route propagation](https://docs.aws.amazon.com/vpc/latest/userguide/WorkWithRouteTables.html#EnableDisableRouteProp) 라우트 테이블에서 `172.16.0.0/16 → vgw-...` 같은 경로를 보면 Propagated 값부터 확인하면 됩니다. 누군가 직접 넣은 경로인지 사내에서 광고한 경로가 전파된 것인지 구분할 수 있습니다.

라우트 테이블의 Routes 탭에서는 Route Origin 열도 함께 보면 좋습니다. 직접 넣은 경로는 `CreateRoute`, 전파된 경로는 `EnableVgwRoutePropagation`으로 표시됩니다. 아래는 콘솔 화면을 가상 값으로 다시 정리한 것입니다.

| Destination    | Target    | Propagated | Route Origin                | 비고                                    |
| -------------- | --------- | ---------- | --------------------------- | --------------------------------------- |
| `10.42.8.0/24` | local     | No         | `CreateRouteTable`          | VPC 자신의 대역                         |
| `172.16.1.0/24` | `vgw-...` | No         | `CreateRoute`               | 직접 추가한 사내 서버 대역              |
| `172.16.0.0/16`   | `vgw-...` | Yes        | `EnableVgwRoutePropagation` | propagation을 켠 테이블에서 보이는 경로 |

### propagation을 꺼 둔 테이블도 있습니다

같은 VPC에서도 서브넷마다 연결된 라우트 테이블이 다를 수 있습니다. 필요한 대역만 지정하려면 정적 경로를 사용하는 방법도 있습니다.

두 방식 모두 통신에는 문제가 없습니다. 라우트 테이블은 "이 대역을 VGW로 보낸다"까지만 정하고, 그 경로를 직접 넣었는지 전파로 받았는지에 따라 VGW 뒤의 동작이 달라지지 않습니다. 차이는 관리 방식에 있습니다.

|           | propagation 켬                                                | propagation 끔                             |
| --------- | ------------------------------------------------------------- | ------------------------------------------ |
| 경로 관리 | 사내 광고가 바뀌면 자동으로 반영됩니다                        | 새 대역이 생길 때마다 직접 추가해야 합니다 |
| 범위      | 사내가 광고한 `172.16.0.0/16` 같은 넓은 대역이 통째로 들어옵니다 | 필요한 대역만 골라서 VGW로 보냅니다        |
| 흔한 실수 | 의도보다 넓게 열립니다                                        | 대역을 빠뜨려 연결되지 않습니다            |

Private VIF를 VGW에 바로 붙일 수도 있습니다. 이 경우 VIF 하나가 VPC 하나만 담당하므로 VPC가 늘어날 때마다 VIF도 늘려야 합니다.

### DXGW는 여러 VGW를 하나의 VIF에 묶습니다

**DXGW(Direct Connect Gateway)**는 이 문제를 풀어 줍니다. VIF를 DXGW에 붙이고 DXGW에 여러 VGW를 연결(association)하면 VIF 하나로 여러 VPC에 접근할 수 있습니다. DXGW는 글로벌 리소스라서 다른 리전, 다른 계정의 VGW도 연결할 수 있습니다. [DXGW 문서](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)

AWS 문서는 DXGW를 **분산된 BGP route reflector**로 설명하고 데이터 트래픽 경로 밖에서 동작한다고 적고 있습니다. DXGW는 "어느 대역이 어느 VGW 뒤에 있는지"라는 경로 정보를 중계하는 역할에 가깝습니다.

DXGW에는 VGW 대신 **TGW(Transit Gateway)**를 연결하는 방식도 있습니다. 이때는 Transit VIF를 씁니다. 여기서는 VGW를 기준으로 살펴봅니다.

정리하면 두 관문의 위치는 다음과 같습니다.

| 이름 | 위치           | 한 줄 요약                           |
| ---- | -------------- | ------------------------------------ |
| VGW  | VPC 바로 옆    | VPC 하나의 출입구                    |
| DXGW | VIF와 VGW 사이 | 여러 VGW를 VIF 하나에 묶는 경로 중계 |

## 3) 어디까지 갈 수 있는지는 경로 광고가 정합니다

회선과 관문이 연결되어 있어도, 어떤 목적지에 갈 수 있는지는 따로 정해집니다. 이것을 정하는 것은 BGP로 주고받는 **경로 광고**입니다. 광고는 "이 대역으로 가는 트래픽은 내 쪽으로 보내라"는 안내판이라고 보면 됩니다.

VIF 상세 화면에는 이 광고가 두 방향으로 나옵니다.

| 항목       | 방향                         | 가상 예시                      |
| ---------- | ---------------------------- | ------------------------------ |
| Accepted   | 사내 → AWS (AWS가 받은 경로) | `172.16.0.0/16`                   |
| Advertised | AWS → 사내 (AWS가 보낸 경로) | `10.42.8.0/24`, `10.42.9.0/24` |

두 줄은 서로 반대 방향으로 보내는 안내라서 한 라우터 안에서 경쟁하지 않습니다.

```text
                Accepted (사내 → AWS)
사내 라우터 ──── 172.16.0.0/16 ────────────────▶ DXGW ─▶ VGW-A, VGW-B
            ◀─── 10.42.8.0/24, 10.42.9.0/24 ─── DXGW
                Advertised (AWS → 사내)

※ 화살표는 경로 광고의 방향입니다. 패킷은 광고와 반대 방향, 즉 광고한 쪽을 향해 흐릅니다.
```

AWS가 사내로 무엇을 광고할지는 DXGW 연결의 **allowed prefixes**가 결정합니다. VGW 연결에서는 이 값이 필터로 동작합니다. allowed prefixes가 VPC CIDR과 같거나 더 넓으면 VPC CIDR이 광고되고 더 좁으면 아무것도 광고되지 않습니다. VGW 방식이라면 Advertised 목록을 "DXGW에 연결된 VPC들의 CIDR"로 읽으면 됩니다. [Allowed prefixes](https://docs.aws.amazon.com/directconnect/latest/UserGuide/allowed-to-prefixes.html)

### 주소 하나를 따라가 봅니다

VPC-A의 라우트 테이블에 다음 두 경로가 있다고 가정합니다.

| 목적지         | 대상  | 출처               |
| -------------- | ----- | ------------------ |
| `10.42.8.0/24` | local | VPC-A 자신         |
| `172.16.0.0/16`   | VGW-A | 사내 광고가 전파됨 |

VPC-A에서 사내 서버 `172.16.1.5`로 보내는 트래픽은 `172.16.0.0/16`에 해당하므로 VGW-A로 나가고 Private VIF를 지나 사내 라우터로 갑니다. 사내 라우터는 Advertised로 받은 `10.42.8.0/24` 경로를 따라 응답을 VPC-A로 돌려보냅니다. 갈 때는 라우트 테이블의 경로가, 돌아올 때는 사내로 광고된 VPC 대역이 있어야 통신이 됩니다.

## 피어링 없이 VPC끼리 통신할 수 있을까? 슈퍼넷 광고의 예외

먼저 기본 동작부터 짚고 넘어가겠습니다. 같은 DXGW에 VGW를 여러 개 연결해도 DXGW가 각 VGW 사이의 트래픽을 자동으로 중계해 주지는 않습니다. 여기서 봐야 할 건 온프레미스 라우터가 AWS 쪽으로 **어떤 목적지 대역을 광고했는가**입니다.

앞의 예에서 VPC-A는 `10.42.8.0/24`, VPC-B는 `10.42.9.0/24`입니다. 사내에서 광고한 `172.16.0.0/16`에는 어느 쪽도 들어가지 않습니다. A에서 B로 요청을 보낼 때 이 사내 경로를 선택할 이유가 없습니다.

그런데 라우팅 항목을 줄이려고 대역을 넓게 묶어 광고하면 어떨까요? [AWS가 설명하는 예외 조건](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)을 보면, 두 VGW가 같은 DXGW와 같은 VIF를 사용하고 두 VPC 대역을 모두 포함하는 상위 대역이 광고되면 Direct Connect 엔드포인트를 통해 VPC 간 통신이 가능해질 수 있습니다.

| 비교할 조건 | 사내 대역만 광고 | 두 VPC를 포함하는 상위 대역도 광고 |
|---|---|---|
| 가상의 광고 경로 | `172.16.0.0/16` | `172.16.0.0/16`과 `10.42.8.0/23` |
| A에서 B로 보낼 때 | 사내 대역과 일치하지 않음 | 추가 경로가 전파되면 B의 주소도 일치 |
| 확인할 점 | B로 향하는 별도 경로가 있는가 | 의도한 범위보다 넓은 경로가 생겼는가 |

### 목적지 주소 하나로 따라가 보기

여기서 **슈퍼넷 광고(supernet advertisement)**란 여러 작은 주소 범위를 포함하는 더 큰 범위를 하나의 경로로 알리는 것을 말합니다. 예시의 `10.42.8.0/23`은 `10.42.8.0`부터 `10.42.9.255`까지입니다. A와 B의 주소가 모두 들어갑니다.

1. A의 `10.42.8.10`에서 B의 `10.42.9.20`으로 요청을 보냅니다. 목적지는 A의 로컬 대역 밖이지만 새로 전파된 `/23` 안에 있으니 VGW-A로 향하는 경로와 일치합니다.
2. B에서 응답할 때 목적지인 `10.42.8.10`도 B의 로컬 대역 밖이고 같은 `/23` 안에 있습니다. B에도 이 경로가 전파돼 있다면 VGW-B로 가는 경로가 잡힙니다.
3. A 내부의 다른 주소로 보내는 요청은 어떨까요? A의 로컬 `/24`가 `/23`보다 구체적이므로 로컬 경로가 우선합니다.

처음에는 AWS가 사내로 보내는 Advertised Routes 쪽을 떠올리기 쉽습니다. 그런데 이 예에서 바꾼 건 반대 방향입니다. **사내에서 AWS로 보낸 슈퍼넷은 AWS 콘솔 기준으로 Accepted Routes에서 확인합니다.** 이 방향을 구분하고 나니 같은 연결 구성에서 목적지에 따라 결과가 달라지는 이유를 이해하기 쉬웠습니다.

이 예시는 양쪽 서브넷에 해당 경로가 있고 다른 우선 경로가 없는 상황을 가정합니다. 라우트 테이블만으로 패킷이 물리적으로 어디까지 갔다가 돌아오는지는 확정할 수 없습니다. 경로가 일치해도 보안 그룹 등에서 차단하면 요청은 성공하지 않습니다.

이런 이유로 경로를 합칠 때 저는 **새로 포함되는 목적지**부터 봅니다. VPC 간 격리가 필요하다면 사내 경로를 더 구체적으로 광고할 수 있는지, 보안 그룹의 허용 범위가 적절한지, 연결 자체를 분리해야 하는지 차례로 검토할 수 있습니다.

## 정리

새 VPC를 연결할 때는 요청과 응답이 각각 어느 경로를 쓰는지 확인하면 됩니다.

| 순서 | 확인할 것                                               | 어디서                             |
| ---- | ------------------------------------------------------- | ---------------------------------- |
| 1    | 새 VPC의 VGW가 DXGW에 연결되어 있고 사내 경로를 받는가  | DXGW association, VIF의 Accepted   |
| 2    | 실제 워크로드 서브넷의 라우트 테이블이 그 경로를 쓰는가 | propagation 또는 정적 경로         |
| 3    | 사내 쪽에 새 VPC 대역으로 돌아오는 경로가 있는가        | allowed prefixes, VIF의 Advertised |
| 4    | 보안 그룹과 사내 방화벽이 해당 포트를 허용하는가        | SG, 사내 방화벽 정책               |

경로가 모두 갖춰져 통신이 된다고 해서 그 연결이 허용된 것은 아닙니다. 새 연결을 만들기 전에 사내 보안 정책상 허용되는 경로인지도 함께 확인해야 합니다.

특히 워크로드가 있는 서브넷에 연결된 라우트 테이블을 확인하세요. 다른 서브넷에서 보이는 경로가 여기에도 있다는 보장은 없습니다.

## 참고자료

- [AWS Direct Connect virtual interfaces](https://docs.aws.amazon.com/directconnect/latest/UserGuide/WorkingWithVirtualInterfaces.html)
- [Direct Connect gateways](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)
- [Allowed prefixes interactions for Direct Connect gateways](https://docs.aws.amazon.com/directconnect/latest/UserGuide/allowed-to-prefixes.html)
- [Amazon VPC: Enable or disable route propagation](https://docs.aws.amazon.com/vpc/latest/userguide/WorkWithRouteTables.html#EnableDisableRouteProp)
- [Amazon VPC: Route priority](https://docs.aws.amazon.com/vpc/latest/userguide/route-tables-priority.html)
