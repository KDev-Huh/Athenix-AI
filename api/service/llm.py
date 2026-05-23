"""
LLMService
==========
Ollama 또는 OpenAI API를 통해 텍스트를 생성하는 서비스.
LLM_BACKEND 환경변수로 백엔드를 선택한다: "ollama" (기본값) | "openai"

situation / message 두 가지 텍스트 생성을 담당한다.
"""

import os

import requests

# ── Ollama 설정 ─────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "EEVE-Korean-10.8B:latest")
OLLAMA_TIMEOUT  = int(os.getenv("OLLAMA_TIMEOUT", "60"))

# ── OpenAI 설정 ──────────────────────────────────────────────────────
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL    = os.getenv("OPENAI_MODEL",   "gpt-4o-mini")
OPENAI_TIMEOUT  = int(os.getenv("OPENAI_TIMEOUT", "60"))

# ── 백엔드 선택 ──────────────────────────────────────────────────────
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai")   # "ollama" | "openai"

# StatsBomb 피치 크기 (좌표 → 미터 환산용)
_SB_W, _SB_H   = 120.0, 80.0
_FIFA_W, _FIFA_H = 105.0, 68.0

# type_name → 한국어 변환
_TYPE_KO = {
    "pass":             "패스",
    "shot":             "슈팅",
    "shot_freekick":    "프리킥 슈팅",
    "shot_penalty":     "페널티킥 슈팅",
    "dribble":          "드리블",
    "take_on":          "돌파",
    "cross":            "크로스",
    "corner_crossed":   "코너킥 크로스",
    "corner_short":     "코너킥 숏패스",
    "freekick_crossed": "프리킥 크로스",
    "freekick_short":   "프리킥 숏패스",
    "throw_in":         "스로인",
    "goalkick":         "골킥",
    "clearance":        "클리어런스",
    "interception":     "인터셉트",
    "tackle":           "태클",
    "foul":             "파울",
    "bad_touch":        "볼 컨트롤 실수",
    "keeper_save":      "골키퍼 세이브",
    "keeper_claim":     "골키퍼 캐치",
    "keeper_punch":     "골키퍼 펀칭",
}


def _sb_to_pct(x: float, y: float) -> tuple[float, float]:
    """StatsBomb 좌표 → 피치 백분율 (0~100) 변환."""
    return round(x / _SB_W * 100, 1), round(y / _SB_H * 100, 1)


def _sb_to_fifa(x: float, y: float) -> tuple[float, float]:
    """StatsBomb 좌표 → FIFA 미터 좌표 변환."""
    return round(x / _SB_W * _FIFA_W, 1), round(y / _SB_H * _FIFA_H, 1)


def _zone_label(fx: float, fy: float) -> str:
    """FIFA 미터 좌표 → 피치 구역 이름 (선수가 이해할 수 있는 표현)."""
    # 가로 구역
    if fx < 35:
        x_zone = "수비 진영"
    elif fx < 70:
        x_zone = "미드필드"
    else:
        x_zone = "공격 진영"

    # 세로 구역
    if fy < 20:
        y_zone = "왼쪽 측면"
    elif fy > 48:
        y_zone = "오른쪽 측면"
    else:
        y_zone = "중앙"

    # 특수 구역 오버라이드
    if fx > 88.5 and 13.85 < fy < 54.15:
        return "페널티 박스"
    if fx > 70 and (fy < 20 or fy > 48):
        return f"공격 진영 {y_zone}"

    return f"{x_zone} {y_zone}"


class LLMService:
    """Ollama 또는 OpenAI 기반 텍스트 생성 서비스.

    LLM_BACKEND 환경변수로 백엔드를 선택한다.
    - "ollama" : 로컬 Ollama 서버 (기본값)
    - "openai" : OpenAI Chat Completions API (OPENAI_API_KEY 필요)
    """

    def _generate(self, prompt: str) -> str:
        """설정된 백엔드로 텍스트를 생성해 반환한다."""
        if LLM_BACKEND == "openai":
            return self._generate_openai(prompt)
        return self._generate_ollama(prompt)

    def _generate_ollama(self, prompt: str) -> str:
        """Ollama /api/generate 엔드포인트를 호출해 텍스트를 반환한다."""
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()

    def _generate_openai(self, prompt: str) -> str:
        """OpenAI Chat Completions API를 호출해 텍스트를 반환한다."""
        if not OPENAI_API_KEY:
            raise EnvironmentError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENAI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
            },
            timeout=OPENAI_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def generate_situation(self, query: dict) -> str:
        """
        감지된 선수 좌표 정보를 바탕으로 현재 경기 상황을 한 문장으로 설명한다.

        Args:
            query: recommender가 반환한 query dict
                   {players, ball_pos, carrier_pos, carrier_team}
        """
        players      = query["players"]
        ball_pos     = query["ball_pos"]
        carrier_pos  = query["carrier_pos"]
        carrier_team = query["carrier_team"]

        ball_fx, ball_fy       = _sb_to_fifa(*ball_pos)
        carrier_fx, carrier_fy = _sb_to_fifa(*carrier_pos)
        ball_zone              = _zone_label(ball_fx, ball_fy)
        carrier_zone           = _zone_label(carrier_fx, carrier_fy)

        teammates  = [p for p in players if p["role"] == 1]
        opponents  = [p for p in players if p["role"] == -1]

        teammate_lines = "\n".join(
            f"  - ({round(_sb_to_fifa(p['x'], p['y'])[0], 1)}m, {round(_sb_to_fifa(p['x'], p['y'])[1], 1)}m)"
            for p in teammates
        )
        opponent_lines = "\n".join(
            f"  - ({round(_sb_to_fifa(p['x'], p['y'])[0], 1)}m, {round(_sb_to_fifa(p['x'], p['y'])[1], 1)}m)"
            for p in opponents
        )

        prompt = (
            "아래는 현재 축구 경기의 선수 배치 데이터입니다. "
            "이 데이터를 보고 지금 어떤 상황인지를 한국어로 한 문장(50자 이내)만 작성하세요.\n"
            "조언이나 지시 없이, 지금 경기 상황을 있는 그대로 묘사하는 문장만 출력하세요.\n"
            "※ 현재는 공격 중인 상황입니다. 피치는 가로 105m, 세로 68m이며 왼쪽(0m)→오른쪽(105m) 방향으로 공격합니다.\n"
            "※ 볼 캐리어는 이 피드백을 받는 선수 본인입니다.\n"
            "※ 절대로 '[볼 캐리어 (본인)]', '[팀원]', '[상대]' 같은 레이블을 출력에 포함하지 마세요.\n"
            "※ 문장만 출력하세요. 레이블, 접두어, 괄호 없이.\n\n"
            "【출력 예시 — 이 형식과 문체를 참고하세요】\n"
            "예시 1) 페널티 박스 우측에서 공을 잡은 본인 주위로 상대 2명이 압박하고 있다.\n"
            "예시 2) 미드필드 중앙에서 볼을 소유한 채 전방 팀원 3명이 넓게 퍼져 있다.\n"
            "예시 3) 공격 진영 왼쪽 측면에서 본인이 공을 잡았고 골문까지 직선 공간이 열려 있다.\n"
            "예시 4) 상대 수비 4명이 골문 앞을 막고 있고 팀원은 오른쪽 공간에 위치해 있다.\n\n"
            f"[볼 캐리어 (본인)]\n"
            f"  - 위치: ({carrier_fx}m, {carrier_fy}m) → {carrier_zone}\n\n"
            f"[공 위치]\n"
            f"  - ({ball_fx}m, {ball_fy}m) → {ball_zone}\n\n"
            f"[팀원 위치] ({len(teammates)}명)\n"
            f"{teammate_lines if teammate_lines else '  - 없음'}\n\n"
            f"[상대 위치] ({len(opponents)}명)\n"
            f"{opponent_lines if opponent_lines else '  - 없음'}\n"
        )
        print(f"\n[LLM - situation 프롬프트]\n{prompt}")
        return self._generate(prompt)

    def generate_message(self, action_type: str, start: dict, end: dict | None) -> str:
        """
        추천 플레이 가이드를 바탕으로 선수에게 전달할 행동 지침을 한 문장으로 생성한다.

        Args:
            action_type: StatsBomb type_name (예: "pass")
            start: {"x": float, "y": float} 액션 시작 좌표 (StatsBomb)
            end:   {"x": float, "y": float} | None 액션 목적지 좌표
        """
        type_ko = _TYPE_KO.get(action_type, action_type)
        start_fx, start_fy = _sb_to_fifa(start["x"], start["y"])
        start_zone = _zone_label(start_fx, start_fy)

        if end is not None:
            end_fx, end_fy = _sb_to_fifa(end["x"], end["y"])
            end_zone = _zone_label(end_fx, end_fy)
            location_desc = f"{start_zone}에서 {end_zone} 방향으로 {type_ko}"
        else:
            location_desc = f"{start_zone}에서 {type_ko}"

        prompt = (
            "당신은 축구 현장 코치입니다. 아래 추천 플레이를 보고 "
            "볼 캐리어 선수에게 전달할 행동 지침을 한국어로 한 문장(50자 이내)만 작성하세요.\n"
            "좌표나 숫자 없이, 선수가 바로 이해할 수 있는 현장감 있는 말투로 작성하세요.\n"
            "※ 이 지침을 받는 선수는 현재 공을 가지고 있는 볼 캐리어 본인입니다.\n"
            f"반드시 '{type_ko}' 동작에 맞는 내용이어야 합니다.\n"
            f"※ '슈팅:', '패스:', '드리블:' 같은 동작 이름 접두어를 절대 출력에 포함하지 마세요.\n"
            "※ 행동 지침 문장만 출력하세요.\n\n"
            "【출력 예시 — 이 형식과 말투를 참고하세요】\n"
            "예시(패스): 오른쪽 동료가 열려 있어, 지금 바로 연결해!\n"
            "예시(슈팅): 골문 왼쪽 구석이 비어 있어, 강하게 때려!\n"
            "예시(드리블): 상대가 벌어져 있어, 앞으로 치고 들어가!\n"
            "예시(크로스): 오른쪽 공간으로 올려, 동료가 들어오고 있어!\n\n"
            f"- 추천 액션: {type_ko}\n"
            f"- 상황: {location_desc}\n"
        )
        print(f"\n[LLM - message 프롬프트]\n{prompt}")
        result = self._generate(prompt)
        # 액션 이름 접두어가 붙어 나오는 경우 제거 (예: "슈팅: ...")
        for ko in _TYPE_KO.values():
            if result.startswith(f"{ko}:") or result.startswith(f"{ko}: "):
                result = result[len(ko):].lstrip(": ").strip()
                break
        return result
