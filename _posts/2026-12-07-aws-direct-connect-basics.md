---
layout: post
title: "AWS 내부망 연결 개념 정리 — VIF, VGW, DXGW로 VPC와 사내망 잇기"
subtitle: "사내망에서 VPC까지 이어지는 Connection·VIF·VGW·DXGW 구조와 경로 광고"
description: "VPC를 사내망과 연결하며 살펴본 Direct Connect 구성을 Connection·VIF·VGW·DXGW 순서로 정리하고, 어디까지 갈 수 있는지를 정하는 BGP 경로 광고와 라우트 테이블을 가상 예시로 설명했습니다. 슈퍼넷 광고 때문에 다른 리전의 VPC끼리도 통신되는 경우를 덧붙였습니다."
date: 2026-12-07 00:00:00 +0900
categories: ["개념 노트"]
tags: [AWS, Direct Connect, Networking, VPC]
comments: true
---

## 들어가며

요즘 인프라를 직접 다룰 일이 많아졌고, 최근에는 VPC를 새로 만들고 사내망에 신규로 연결도 하게 됐습니다.

예전에 VPC에서 사내망에 접속해야 했을 때는 라우트 테이블에 사내 대역을 추가하자 연결이 됐습니다. 기존 구성에 Direct Connect가 있어서 그걸로 연결됐다는 정도만 알고 있었습니다. 그때는 정신없이 일을 처리하던 때라 원리를 짚고 넘어가지 못했습니다. 연결되는 것만 확인하고 다음 일로 넘어갔습니다.

돌아보면 질문이 하나 남아 있었습니다. 라우트 테이블에 대역 하나를 추가했을 뿐인데 왜 사내망에 연결됐을까요?

이번에 새 VPC를 만들게 된 김에 원리를 정리해 보기로 했습니다.

이 글에서는 AWS의 VPC를 **내부망**, 회사의 온프레미스 네트워크를 **사내망**이라고 부르겠습니다. 내부망과 사내망을 잇는 방법에는 인터넷 위에 암호화 터널을 만드는 Site-to-Site VPN과 전용 회선을 쓰는 Direct Connect가 있습니다. 제가 다룬 환경은 Direct Connect였기 때문에 이 글은 **Direct Connect로 내부망과 사내망을 잇는 구조**만 정리합니다. 용어를 위치별로 나누고, 어디까지 갈 수 있는지는 무엇이 정하는지 살펴본 뒤 앞의 질문에 답합니다. 마지막에는 피어링 없이 다른 리전의 VPC끼리도 통신되던 이유를 덧붙입니다. 글에 나오는 주소와 구성은 모두 설명을 위한 가상 예시입니다.

## 전체 그림 먼저

```text
[사내망]                    [DX location]                [AWS]

사내 라우터 ── Connection ──┐
(10.0.0.0/8 광고)           │
                (전용 회선) │
                            └─ Private VIF ── DXGW ──┬── VGW-A ── VPC-A (10.42.8.0/24)
                              (VLAN + BGP)            └── VGW-B ── VPC-B (10.42.9.0/24)
```

왼쪽에서 오른쪽으로 읽으면 **회선 → 회선 위의 논리 통로 → AWS 쪽 관문** 순서입니다. 하나씩 보겠습니다.

## 1) Connection과 VIF: 회선과 그 위의 통로

**Connection**은 사내 라우터와 AWS Direct Connect location 사이의 물리 회선입니다. 직접 회선을 받는 dedicated connection과, 파트너가 회선 일부를 나눠 주는 hosted connection이 있습니다.

회선만 있다고 바로 통신이 되지는 않습니다. 회선 위에 **VIF(Virtual Interface)**를 만들어야 합니다. VIF는 VLAN 태그로 나눈 논리 통로이고 VIF마다 사내 라우터와 AWS 사이에 BGP 세션이 열립니다. 회선 하나에 VIF를 여러 개 만들 수 있으니, 도로 하나에 차선을 여러 개 그은 것으로 이해하면 편했습니다.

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

라우트 테이블에서 **route propagation**을 켜면, VGW가 BGP로 받은 경로가 라우트 테이블에 자동으로 들어갑니다. 직접 입력한 경로와 달리 콘솔에서 Propagated 항목이 `Yes`로 표시됩니다. [Route propagation](https://docs.aws.amazon.com/vpc/latest/userguide/WorkWithRouteTables.html#EnableDisableRouteProp) 라우트 테이블에서 `10.0.0.0/8 → vgw-...` 같은 경로를 보면 Propagated 값부터 확인하면 됩니다. 누군가 직접 넣은 경로인지 사내에서 광고한 경로가 전파된 것인지 구분할 수 있습니다.

라우트 테이블의 Routes 탭에서는 Route Origin 열도 함께 보면 좋습니다. 직접 넣은 경로는 `CreateRoute`, 전파된 경로는 `EnableVgwRoutePropagation`으로 표시됩니다. 아래는 콘솔 화면을 가상 값으로 다시 정리한 것입니다.

| Destination    | Target    | Propagated | Route Origin                | 비고                                    |
| -------------- | --------- | ---------- | --------------------------- | --------------------------------------- |
| `10.42.8.0/24` | local     | No         | `CreateRouteTable`          | VPC 자신의 대역                         |
| `10.10.1.0/24` | `vgw-...` | No         | `CreateRoute`               | 직접 추가한 사내 서버 대역              |
| `10.0.0.0/8`   | `vgw-...` | Yes        | `EnableVgwRoutePropagation` | propagation을 켠 테이블에서 보이는 경로 |

### propagation을 꺼 둔 테이블도 있습니다

제가 처음 대역을 추가했던 VPC가 이런 경우였습니다. 같은 DXGW에 연결된 다른 VPC는 propagation으로 `10.0.0.0/8`이 들어와 있어서 사내 서버에 바로 접속됐습니다. 반면 이 VPC의 라우트 테이블은 propagation이 꺼져 있었고 필요한 대역만 정적 경로로 넣어 두는 방식이었습니다. 사내 서버 대역으로 가는 경로가 없었기 때문에 연결되지 않았고, 그 대역을 VGW로 보내는 경로를 추가하자 연결됐습니다.

두 방식 모두 통신에는 문제가 없습니다. 라우트 테이블은 "이 대역을 VGW로 보낸다"까지만 정하고, 그 경로를 직접 넣었는지 전파로 받았는지에 따라 VGW 뒤의 동작이 달라지지 않습니다. 차이는 관리 방식에 있습니다.

|           | propagation 켬                                                | propagation 끔                             |
| --------- | ------------------------------------------------------------- | ------------------------------------------ |
| 경로 관리 | 사내 광고가 바뀌면 자동으로 반영됩니다                        | 새 대역이 생길 때마다 직접 추가해야 합니다 |
| 범위      | 사내가 광고한 `10.0.0.0/8` 같은 넓은 대역이 통째로 들어옵니다 | 필요한 대역만 골라서 VGW로 보냅니다        |
| 흔한 실수 | 의도보다 넓게 열립니다                                        | 대역을 빠뜨려 연결되지 않습니다            |

Private VIF를 VGW에 바로 붙일 수도 있습니다. 이 경우 VIF 하나가 VPC 하나만 담당하므로 VPC가 늘어날 때마다 VIF도 늘려야 합니다.

### DXGW는 여러 VGW를 하나의 VIF에 묶습니다

**DXGW(Direct Connect Gateway)**는 이 문제를 풀어 줍니다. VIF를 DXGW에 붙이고 DXGW에 여러 VGW를 연결(association)하면 VIF 하나로 여러 VPC에 접근할 수 있습니다. DXGW는 글로벌 리소스라서 다른 리전, 다른 계정의 VGW도 연결할 수 있습니다. [DXGW 문서](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/aws-direct-connect-basics/dxgw-attachments.png' | relative_url }}" alt="DXGW의 Attachments 탭" width="1460" height="236">
  <figcaption>그림 1. DXGW의 Attachments 탭입니다. Private VIF 2개가 같은 DXGW에 붙어 있습니다. VIF ID와 계정은 가렸습니다.</figcaption>
</figure>

제가 가장 오해했던 부분은 DXGW가 패킷이 지나가는 장비라는 생각이었습니다. AWS 문서는 DXGW를 **분산된 BGP route reflector**로 설명하고 데이터 트래픽 경로 밖에서 동작한다고 적고 있습니다. DXGW는 "어느 대역이 어느 VGW 뒤에 있는지"라는 경로 정보를 중계하는 역할에 가깝습니다.

DXGW에는 VGW 대신 **TGW(Transit Gateway)**를 연결하는 방식도 있습니다. 이때는 Transit VIF를 씁니다. 제가 다룬 환경은 VGW 방식이라 이 글에서는 그런 방식이 있다는 것만 적어 둡니다.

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
| Accepted   | 사내 → AWS (AWS가 받은 경로) | `10.0.0.0/8`                   |
| Advertised | AWS → 사내 (AWS가 보낸 경로) | `10.42.8.0/24`, `10.42.9.0/24` |

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/aws-direct-connect-basics/vif-accepted-routes.png' | relative_url }}" alt="VIF 상세 화면의 Accepted Routes 탭" width="1460" height="338">
  <figcaption>그림 2. Private VIF의 Accepted Routes 탭입니다. 사내에서 받은 경로 가운데 첫 줄이 <code>10.0.0.0/8</code>이고, 나머지 경로와 사내 쪽 ASN은 가렸습니다.</figcaption>
</figure>

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/aws-direct-connect-basics/vif-advertised-routes.png' | relative_url }}" alt="VIF 상세 화면의 Advertised Routes 탭" width="1458" height="464">
  <figcaption>그림 3. 같은 VIF의 Advertised Routes 탭입니다. 사내로 보낸 경로 8개는 DXGW에 연결된 VPC 8개의 CIDR이며, 실제 대역은 가렸습니다. AS path의 64512는 AWS 쪽 ASN입니다.</figcaption>
</figure>

두 줄은 서로 반대 방향으로 보내는 안내라서 한 라우터 안에서 경쟁하지 않습니다.

```text
                Accepted (사내 → AWS)
사내 라우터 ──── 10.0.0.0/8 ────────────────▶ DXGW ─▶ VGW-A, VGW-B
            ◀─── 10.42.8.0/24, 10.42.9.0/24 ─── DXGW
                Advertised (AWS → 사내)

※ 화살표는 경로 광고의 방향입니다. 패킷은 광고와 반대 방향, 즉 광고한 쪽을 향해 흐릅니다.
```

AWS가 사내로 무엇을 광고할지는 DXGW 연결의 **allowed prefixes**가 결정합니다. VGW 연결에서는 이 값이 필터로 동작합니다. allowed prefixes가 VPC CIDR과 같거나 더 넓으면 VPC CIDR이 광고되고 더 좁으면 아무것도 광고되지 않습니다. VGW 방식이라면 Advertised 목록을 "DXGW에 연결된 VPC들의 CIDR"로 읽으면 됩니다. [Allowed prefixes](https://docs.aws.amazon.com/directconnect/latest/UserGuide/allowed-to-prefixes.html)

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/aws-direct-connect-basics/dxgw-gateway-associations.png' | relative_url }}" alt="DXGW의 Gateway associations 탭" width="1459" height="450">
  <figcaption>그림 4. DXGW 하나에 여러 리전의 VGW 8개가 연결된 화면입니다. VGW 방식이므로 연결마다 Allowed prefixes가 해당 VPC CIDR이고, 이 값이 앞의 Advertised Routes 8개가 됩니다. ID·계정·대역과 서울 외 리전은 가렸습니다.</figcaption>
</figure>

### 주소 하나를 따라가 봅니다

VPC-A의 라우트 테이블에 다음 두 경로가 있다고 가정합니다.

| 목적지         | 대상  | 출처               |
| -------------- | ----- | ------------------ |
| `10.42.8.0/24` | local | VPC-A 자신         |
| `10.0.0.0/8`   | VGW-A | 사내 광고가 전파됨 |

VPC-A에서 사내 서버 `10.10.1.5`로 보내는 트래픽은 `10.0.0.0/8`에 해당하므로 VGW-A로 나가고, Private VIF를 지나 사내 라우터로 갑니다. 사내 라우터는 Advertised로 받은 `10.42.8.0/24` 경로를 따라 응답을 VPC-A로 돌려보냅니다. 갈 때는 라우트 테이블의 경로가, 돌아올 때는 사내로 광고된 VPC 대역이 있어야 통신이 됩니다.

## 덧붙여: 다른 리전의 VPC끼리도 통신됐던 이유

구성을 만들면서 신기했던 점이 하나 있습니다. 피어링도 Transit Gateway도 없는데 서로 다른 리전의 VPC끼리 통신이 됐습니다. 실제로 다른 리전 VPC에 둔 로드밸런서에서 서울 리전 EKS의 프록시로 트래픽을 보내 사내망까지 잇는 구성을 만들어 쓰고 있습니다. 두 VPC를 직접 잇는 연결은 없고, 라우트 테이블에는 VGW로 보내는 경로만 있습니다.

DXGW가 VPC끼리 이어 주는 것이라고 생각하기 쉽지만 AWS 문서는 반대로 적고 있습니다. 같은 DXGW에 연결된 VGW끼리는 DXGW를 통해 트래픽을 주고받을 수 없습니다. 다만 2021년 11월부터 예외가 하나 있습니다. 여러 VPC의 VGW가 **같은 DXGW와 같은 VIF**에 연결되어 있고 사내에서 그 VPC들을 포함하는 **슈퍼넷**(예: `10.0.0.0/8`)을 광고하면, VPC들이 Direct Connect endpoint를 통해 서로 통신할 수 있습니다. [DXGW 문서](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)

이 예외 조건에는 리전 제한이 없습니다. 앞에서 본 것처럼 DXGW는 다른 리전의 VGW도 연결할 수 있으므로, 리전이 다른 VPC도 이 조건을 만족할 수 있습니다.

서울 리전의 VPC-A(`10.42.8.0/24`)와 다른 리전의 VPC-B(`10.42.9.0/24`)가 같은 DXGW·같은 VIF에 연결되어 있다고 가정합니다. VPC-A에서 VPC-B의 주소 `10.42.9.7`로 보내면 이 주소도 `10.0.0.0/8` 안에 있으므로 VGW-A로 나갑니다. 라우트 테이블은 여러 경로가 겹치면 가장 구체적인 경로를 고르는데(최장 prefix 일치), 여기서 일치하는 경로는 `/8` 하나뿐입니다. [Route priority](https://docs.aws.amazon.com/vpc/latest/userguide/route-tables-priority.html) 한편 VPC-B 대역은 같은 VIF로 사내에 광고되고 있으므로 이 트래픽은 VPC-B 쪽으로 다시 전달될 수 있습니다. 라우트 테이블에 VPC-B 대역을 정적 경로로 넣어 둔 경우도 VGW-A로 나간다는 점은 같습니다.

```text
[서울 리전] VPC-A (10.42.8.5)
  │ ① 목적지 10.42.9.7은 10.0.0.0/8에 해당 → VGW-A로 보냄
  ▼
VGW-A ── DXGW / Private VIF ── Direct Connect endpoint
                                   │ ② 10.42.9.0/24는 같은 VIF로 광고된 VPC-B 대역
                                   ▼
[다른 리전] VGW-B ── VPC-B (10.42.9.7)

※ AWS 문서 설명을 바탕으로 그린 논리 경로입니다. 실제 패킷이 어디서 되돌아오는지는 확인하지 않았습니다.
```

통신이 되는 것은 직접 확인했지만, 패킷이 실제로 DX location에서 되돌아오는지 사내 라우터까지 다녀오는지는 확인하지 못했습니다. 위 설명은 제가 만든 구성과 AWS 문서가 맞아떨어지는 범위까지입니다.

반대로 이런 통신을 원하지 않는다면, AWS 문서는 보안 그룹으로 VPC 간 트래픽을 막거나, 사내에서 슈퍼넷 대신 VPC 대역과 겹치지 않는 구체적인 경로를 광고하거나, VPC마다 DXGW를 따로 두는 방법을 안내합니다.

## 정리

들어가며의 질문으로 돌아가 보겠습니다. 라우트 테이블에 대역만 추가했는데 사내망에 연결된 것은, 그 경로가 필요한 조건 중 하나였고 나머지 조건은 이미 갖춰져 있었기 때문입니다. 새 VPC를 사내망에 붙인다면 다음 네 가지를 차례로 확인해야 합니다.

| 순서 | 확인할 것                                               | 어디서                             |
| ---- | ------------------------------------------------------- | ---------------------------------- |
| 1    | 새 VPC의 VGW가 DXGW에 연결되어 있고 사내 경로를 받는가  | DXGW association, VIF의 Accepted   |
| 2    | 실제 워크로드 서브넷의 라우트 테이블이 그 경로를 쓰는가 | propagation 또는 정적 경로         |
| 3    | 사내 쪽에 새 VPC 대역으로 돌아오는 경로가 있는가        | allowed prefixes, VIF의 Advertised |
| 4    | 보안 그룹과 사내 방화벽이 해당 포트를 허용하는가        | SG, 사내 방화벽 정책               |

경로가 모두 갖춰져 통신이 된다고 해서 그 연결이 허용된 것은 아닙니다. 새 연결을 만들기 전에 사내 보안 정책상 허용되는 경로인지도 함께 확인해야 합니다.

라우트 테이블을 확인할 때는 VPC 안의 아무 테이블이나 보지 말고 실제 워크로드가 있는 서브넷에 연결된 테이블을 봐야 합니다. 저도 같은 VPC 안에서 propagation을 켠 테이블과 정적 경로만 둔 테이블이 섞여 있는 것을 보고 나서야 이 점을 알았습니다.

같은 DXGW에 새 VPC를 붙이면 사내망뿐 아니라 다른 VPC와도 통신될 수 있다는 점도 함께 기억해 두면 좋습니다.

## 참고자료

- [AWS Direct Connect virtual interfaces](https://docs.aws.amazon.com/directconnect/latest/UserGuide/WorkingWithVirtualInterfaces.html)
- [Direct Connect gateways](https://docs.aws.amazon.com/directconnect/latest/UserGuide/direct-connect-gateways-intro.html)
- [Allowed prefixes interactions for Direct Connect gateways](https://docs.aws.amazon.com/directconnect/latest/UserGuide/allowed-to-prefixes.html)
- [Amazon VPC: Enable or disable route propagation](https://docs.aws.amazon.com/vpc/latest/userguide/WorkWithRouteTables.html#EnableDisableRouteProp)
- [Amazon VPC: Route priority](https://docs.aws.amazon.com/vpc/latest/userguide/route-tables-priority.html)
