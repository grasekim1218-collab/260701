import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI
import json
import io
import traceback

# ==========================================
# 1. 페이지 설정 및 초기화
# ==========================================
st.set_page_config(
    page_title="Streamlit — 파이썬으로 만드는 웹앱",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 한글 폰트 깨짐 방지 (Matplotlib)
plt.rcParams['font.family'] = 'Malgun Gothic' # 윈도우의 경우
plt.rcParams['axes.unicode_minus'] = False
# Streamlit Cloud 환경 등 리눅스 환경을 위한 폰트 설정 예외처리
try:
    import matplotlib.font_manager as fm
    font_list = [f.name for f in fm.fontManager.ttflist]
    if 'NanumGothic' in font_list:
        plt.rcParams['font.family'] = 'NanumGothic'
except:
    pass

# ==========================================
# 2. 사이드바 (Sidebar) UI
# ==========================================
with st.sidebar:
    st.title("사이드바\n(Sidebar)")
    st.divider()
    
    st.subheader("🔑 API 키 입력")
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    
    st.subheader("📁 CSV 파일 업로드")
    uploaded_file = st.file_uploader("데이터 파일을 선택하세요", type=['csv'])
    
    st.subheader("⚙️ 설정 옵션")
    ai_model = st.selectbox("AI 모델 선택", ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"])
    st.caption("GPT-4 기반 모델을 권장합니다.")

# ==========================================
# 3. 메인 화면 (Main Area) UI & 로직
# ==========================================
st.title("Streamlit — 파이썬으로 만드는 웹앱")
st.markdown("HTML/JS 없이 파이썬만으로 데이터 앱을 빠르게 제작")
st.divider()

if uploaded_file is not None:
    try:
        # 데이터 로드
        df = pd.read_csv(uploaded_file)
        
        # [섹션 1] 데이터 미리보기
        with st.container(border=True):
            st.subheader("📊 데이터 미리보기")
            st.caption("업로드한 CSV의 첫 5행 표시 / df.head() 자동 출력")
            st.dataframe(df.head(), use_container_width=True)
            
        # [섹션 2] 질문 입력창
        with st.container(border=True):
            st.subheader("❓ 질문 입력창")
            user_question = st.text_area(
                "데이터에 대해 궁금한 점을 자연어로 질문해 주세요.", 
                placeholder="예: 이 데이터의 전반적인 변화 추세는 어때? 핵심 인사이트를 도출해줘."
            )
            analyze_button = st.button("AI 분석 시작 ✨", type="primary")

        # [분석 로직 실행]
        if analyze_button:
            if not api_key:
                st.error("사이드바에 OpenAI API Key를 입력해주세요.")
            elif not user_question:
                st.warning("질문을 입력해주세요.")
            else:
                with st.spinner("AI가 데이터를 분석하고 시각화 코드를 생성 중입니다..."):
                    try:
                        # OpenAI 클라이언트 초기화
                        client = OpenAI(api_key=api_key)
                        
                        # 데이터 요약 정보 생성 (전체 데이터를 보내면 토큰 낭비/에러 발생)
                        buffer = io.StringIO()
                        df.info(buf=buffer)
                        df_info = buffer.getvalue()
                        df_describe = df.describe(include='all').to_string()
                        columns_list = df.columns.tolist()
                        
                        # LLM 프롬프트 구성 (JSON 형태로 응답받기 위함)
                        prompt = f"""
                        당신은 최고 수준의 데이터 분석가이자 파이썬 시각화 전문가입니다.
                        사용자가 업로드한 데이터프레임 'df'의 정보는 다음과 같습니다:
                        
                        [컬럼 목록]
                        {columns_list}
                        
                        [데이터 정보]
                        {df_info}
                        
                        [데이터 통계 요약]
                        {df_describe}
                        
                        사용자의 질문: "{user_question}"
                        
                        다음 두 가지를 포함하여 반드시 유효한 JSON 형식으로 응답하세요:
                        1. "code": 사용자의 질문에 답하기 위해 matplotlib와 seaborn을 사용하여 데이터 'df'를 시각화하는 파이썬 코드.
                           - 반드시 1행 2열의 서브플롯(subplots)으로 2개의 차트를 생성하세요.
                           - 변수명은 반드시 `fig`와 `axes`를 사용하세요. (예: `fig, axes = plt.subplots(1, 2, figsize=(15, 6))`)
                           - `plt.show()`는 절대 사용하지 마세요. `fig` 객체만 생성하면 됩니다.
                           - 코드 내에서 `df`라는 변수가 이미 존재한다고 가정하고 코드를 작성하세요.
                           - 한글 폰트가 깨지지 않도록 영문을 권장하거나, 데이터의 특성을 잘 보여주는 차트를 선택하세요.
                        2. "analysis": 차트와 데이터 통계를 바탕으로 한 전문적인 분석 결과, 인사이트 및 정책/액션 제안 (마크다운 포맷).
                        """

                        response = client.chat.completions.create(
                            model=ai_model,
                            response_format={"type": "json_object"},
                            messages=[
                                {"role": "system", "content": "You are a data expert. Always respond in valid JSON format containing 'code' and 'analysis' keys."},
                                {"role": "user", "content": prompt}
                            ],
                            temperature=0.2
                        )
                        
                        # 응답 파싱
                        result = json.loads(response.choices[0].message.content)
                        generated_code = result.get("code", "")
                        analysis_text = result.get("analysis", "")
                        
                        # [섹션 3] 시각화 자동 생성
                        with st.container(border=True):
                            st.subheader("📈 시각화 자동 생성")
                            st.caption("GPT가 추천한 차트 2개 자동 생성 / matplotlib + seaborn 사용")
                            
                            # 생성된 코드 안전하게 실행하기 위한 네임스페이스 설정
                            local_namespace = {
                                'df': df, 
                                'plt': plt, 
                                'sns': sns, 
                                'pd': pd, 
                                'st': st
                            }
                            
                            try:
                                # AI가 생성한 코드 실행
                                exec(generated_code, globals(), local_namespace)
                                
                                # 실행 결과에서 fig 객체 가져오기
                                fig = local_namespace.get('fig')
                                if fig:
                                    st.pyplot(fig)
                                    with st.expander("생성된 파이썬 코드 보기"):
                                        st.code(generated_code, language='python')
                                else:
                                    st.error("생성된 코드에서 'fig' 객체를 찾을 수 없습니다.")
                                    st.code(generated_code, language='python')
                                    
                            except Exception as e:
                                st.error("시각화 코드를 실행하는 중 오류가 발생했습니다.")
                                st.error(f"오류 내용: {str(e)}")
                                st.code(generated_code, language='python')
                                st.code(traceback.format_exc(), language='text')

                        # [섹션 4] AI 분석 결과
                        with st.container(border=True):
                            st.subheader("✨ AI 분석 결과")
                            st.caption("GPT가 데이터를 해석하여 인사이트와 제안 제공")
                            st.markdown(analysis_text)
                            
                    except Exception as e:
                        st.error(f"AI 분석 중 오류가 발생했습니다: {str(e)}")
                        
    except pd.errors.EmptyDataError:
        st.error("업로드된 CSV 파일이 비어있습니다.")
    except Exception as e:
        st.error(f"파일을 읽는 중 오류가 발생했습니다: {str(e)}")
        
else:
    # 파일을 업로드하지 않았을 때의 안내 화면
    with st.container(border=True):
        st.info("👈 사이드바에서 CSV 파일을 업로드하여 데이터 분석 앱을 시작해 보세요.")