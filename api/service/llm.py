"""
LLMService
==========
Ollama 또는 OpenAI API를 통해 텍스트를 생성하는 서비스.
LLM_BACKEND 환경변수로 백엔드를 선택한다: "ollama" (기본값) | "openai"

situation / message 두 가지 텍스트 생성을 담당한다.
"""

import os
import re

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
            print(f"[LLMService] 백엔드: OpenAI ({OPENAI_MODEL})")
            return self._generate_openai(prompt)
        print(f"[LLMService] 백엔드: Ollama ({OLLAMA_MODEL})")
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

    def _generate_openai(self, prompt: str, json_mode: bool = False) -> str:
        """OpenAI Chat Completions API를 호출해 텍스트를 반환한다."""
        if not OPENAI_API_KEY:
            raise EnvironmentError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        body = {
            "model": OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=OPENAI_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _generate_json(self, prompt: str) -> str:
        """JSON 응답을 보장하는 방식으로 텍스트를 생성한다."""
        if LLM_BACKEND == "openai":
            print(f"[LLMService] 백엔드: OpenAI ({OPENAI_MODEL})")
            return self._generate_openai(prompt, json_mode=True)
        print(f"[LLMService] 백엔드: Ollama ({OLLAMA_MODEL})")
        return self._generate_ollama(prompt)

    def generate(
        self,
        query:       dict,
        action_type: str,
        start:       dict,
        end:         dict | None,
    ) -> tuple[str, str]:
        """
        situation + message 를 단일 LLM 요청으로 생성해 (situation, message) 튜플로 반환한다.

        Args:
            query:       recommender query dict {players, ball_pos, carrier_pos, carrier_team}
            action_type: StatsBomb type_name (예: "shot")
            start:       {"x": float, "y": float} 공 위치 (StatsBomb)
            end:         {"x": float, "y": float} | None 액션 목적지 (StatsBomb)
        """
        import json as _json

        # ── 선수 배치 데이터 구성 ──────────────────────────────────────────────
        players      = query["players"]
        ball_pos     = query["ball_pos"]
        carrier_pos  = query["carrier_pos"]
        carrier_team = query["carrier_team"]

        ball_fx, ball_fy       = _sb_to_fifa(*ball_pos)
        carrier_fx, carrier_fy = _sb_to_fifa(*carrier_pos)
        ball_zone              = _zone_label(ball_fx, ball_fy)
        carrier_zone           = _zone_label(carrier_fx, carrier_fy)

        teammates = [p for p in players if p["role"] == 1]
        opponents = [p for p in players if p["role"] == -1]

        teammate_lines = "\n".join(
            f"  - ({round(_sb_to_fifa(p['x'], p['y'])[0], 1)}m, {round(_sb_to_fifa(p['x'], p['y'])[1], 1)}m)"
            for p in teammates
        )
        opponent_lines = "\n".join(
            f"  - ({round(_sb_to_fifa(p['x'], p['y'])[0], 1)}m, {round(_sb_to_fifa(p['x'], p['y'])[1], 1)}m)"
            for p in opponents
        )

        # ── 액션 설명 구성 ────────────────────────────────────────────────────
        type_ko    = _TYPE_KO.get(action_type, action_type)
        start_fx, start_fy = _sb_to_fifa(start["x"], start["y"])
        start_zone = _zone_label(start_fx, start_fy)

        if end is not None:
            end_fx, end_fy = _sb_to_fifa(end["x"], end["y"])
            end_zone       = _zone_label(end_fx, end_fy)
            location_desc  = f"{start_zone}에서 {end_zone} 방향으로 {type_ko}"
        else:
            location_desc = f"{start_zone}에서 {type_ko}"

        # ── 통합 프롬프트 ─────────────────────────────────────────────────────
        msg_example = (
            f"지금 바로 드리블로 치고 들어가, 앞 공간이 열려 있어!" if type_ko == "드리블" else
            f"골문 왼쪽 구석이 비어 있어, 슈팅으로 강하게 때려!" if type_ko == "슈팅" else
            f"오른쪽 동료가 열려 있어, 지금 바로 패스로 연결해!" if type_ko == "패스" else
            f"측면 공간으로 크로스 올려, 동료가 들어오고 있어!"
        )

        prompt = (
            "당신은 축구 현장 코치입니다. 아래 두 가지 데이터를 각각 읽고 응답하세요.\n"
            "반드시 아래 JSON 형식을 그대로 지켜서 출력하세요. 키 이름은 반드시 정확히 \"situation\"과 \"message\"이어야 합니다.\n"
            "마크다운·설명·추가 텍스트 없이 순수 JSON만 출력하세요.\n\n"
            '출력 형식: {"situation": "...", "message": "..."}\n\n'
            "=== situation 작성 규칙 ===\n"
            "아래 [선수 배치] 데이터만 보고 현재 경기 상황을 한국어 한 문장(50자 이내)으로 묘사하세요.\n"
            "- 조언·지시 없이 지금 어떤 상황인지만 서술\n"
            "- 볼 캐리어는 피드백 받는 선수 본인\n"
            "- 레이블·접두어·괄호 없이 문장만\n"
            "- 예시: 수비 진영 오른쪽에서 볼을 잡은 본인 주위로 상대 2명이 압박 중이다.\n\n"
            "=== message 작성 규칙 ===\n"
            "아래 [추천 액션] 데이터만 보고 볼 캐리어에게 전달할 행동 지침을 한국어 한 문장(50자 이내)으로 작성하세요.\n"
            f"- 문장 안에 반드시 '{type_ko}'라는 단어를 자연스럽게 포함하세요\n"
            "- 좌표·숫자 없이 현장감 있는 말투\n"
            f"- 예시: {msg_example}\n\n"
            "=== 데이터 ===\n\n"
            "[선수 배치]\n"
            "※ 공격 방향: 왼쪽(0m) → 오른쪽(105m), 피치 크기: 105m × 68m\n"
            f"볼 캐리어(본인): ({carrier_fx}m, {carrier_fy}m)\n"
            f"공 위치: ({ball_fx}m, {ball_fy}m)\n"
            f"팀원 ({len(teammates)}명): {teammate_lines.replace(chr(10), ', ').replace('  - ', '') or '없음'}\n"
            f"상대 ({len(opponents)}명): {opponent_lines.replace(chr(10), ', ').replace('  - ', '') or '없음'}\n\n"
            "[추천 액션]\n"
            f"액션: {type_ko}\n"
            f"설명: {location_desc}\n"
        )
        print(f"\n[LLM - 통합 프롬프트]\n{prompt}")

        raw = self._generate_json(prompt)
        print(f"[LLM - 원본 응답]\n{raw}")

        # JSON 파싱 — 키 오타·여분 텍스트·복수 블록에 모두 대응
        situation, message = "", ""
        try:
            # 중괄호 depth를 세어 첫 번째 완전한 JSON 객체만 추출
            start_idx = raw.find("{")
            if start_idx == -1:
                raise ValueError("JSON 블록 없음")
            depth, end_idx = 0, start_idx
            for i, ch in enumerate(raw[start_idx:], start_idx):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i
                        break
            parsed = _json.loads(raw[start_idx:end_idx + 1])

            # 1순위: 정확한 키
            situation = str(parsed.get("situation", "")).strip()
            message   = str(parsed.get("message", "")).strip()

            # 2순위: 키에 "sit" / "mes" 포함 여부로 검색 (오타 대응)
            if not situation or not message:
                for k, v in parsed.items():
                    kl = k.lower()
                    if not situation and "sit" in kl:
                        situation = str(v).strip()
                    if not message and "mes" in kl:
                        message = str(v).strip()

            # 3순위: 값이 2개라면 순서대로 배정
            if (not situation or not message) and len(parsed) == 2:
                vals = list(parsed.values())
                situation = str(vals[0]).strip()
                message   = str(vals[1]).strip()

        except Exception as e:
            print(f"[LLM 파싱 오류] {e}  raw={raw!r}")
            situation = raw.strip()
            message   = ""

        # 액션 이름 접두어 후처리
        for ko in _TYPE_KO.values():
            if message.startswith(f"{ko}:") or message.startswith(f"{ko}: "):
                message = message[len(ko):].lstrip(": ").strip()
                break

        return situation, message
