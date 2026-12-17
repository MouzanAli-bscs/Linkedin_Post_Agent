import os
import re
import streamlit as st
from groq import Groq

st.set_page_config(page_title='LinkedIn Post Agent', page_icon='💼', layout='centered')


def get_key():
    try:
        value = st.secrets.get('GROQ_API_KEY', '')
    except Exception:
        value = ''
    return ''.join(c for c in str(value or os.getenv('GROQ_API_KEY', '')) if ord(c) < 128).strip()


def unicode_style(text, upper, lower, digits=None):
    return ''.join(chr(upper + ord(c)-65) if 'A' <= c <= 'Z' else chr(lower + ord(c)-97) if 'a' <= c <= 'z' else chr(digits + ord(c)-48) if digits and '0' <= c <= '9' else c for c in text)


def format_for_linkedin(text):
    urls = []
    def protect(m):
        urls.append(m.group(0))
        return f'\x00{len(urls)-1}\x00'
    text = re.sub(r'https?://[^\s<>]+', protect, text)
    text = re.sub(r'(?m)^\s*```[^\n]*$', '', text)
    text = re.sub(r'(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$', '', text)
    bold = lambda s: unicode_style(s, 0x1D5D4, 0x1D5EE, 0x1D7EC)
    italic = lambda s: unicode_style(s, 0x1D608, 0x1D622)
    both = lambda s: unicode_style(s, 0x1D63C, 0x1D656)
    text = re.sub(r'\*\*\*([^\n]+?)\*\*\*', lambda m: both(m[1]), text)
    text = re.sub(r'\*\*([^\n]+?)\*\*|__([^\n]+?)__|//([^\n]+?)//', lambda m: bold(next(g for g in m.groups() if g is not None)), text)
    text = re.sub(r'(?m)^#{1,6}[ \t]+(.+)$', lambda m: bold(m[1]), text)
    text = re.sub(r'(?m)^[ \t]*[-*][ \t]+', '• ', text)
    text = re.sub(r'(?<!\w)\*([^*\n]+?)\*(?!\w)|(?<!\w)_([^_\n]+?)_(?!\w)', lambda m: italic(m[1] or m[2]), text)
    text = re.sub(r'\x00(\d+)\x00', lambda m: urls[int(m[1])], text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def split_into_linkedin_chunks(text, limit=2950):
    def size(s):
        return len(s.encode('utf-16-le')) // 2
    if size(text) <= 3000:
        return [text]
    parts = []
    budget = limit - 32
    while text:
        if size(text) <= budget:
            parts.append(text)
            break
        end = 0
        units = 0
        for c in text:
            units += 2 if ord(c) > 0xffff else 1
            if units > budget:
                break
            end += 1
        window = text[:end]
        cuts = [window.rfind('\n\n')]
        cuts += [m.end() for m in re.finditer(r'[.!?](?=\s)', window)]
        cut = max(cuts)
        if cut < end // 2:
            cut = max(window.rfind(' '), window.rfind('\n'))
        if cut < end // 2:
            cut = end
        parts.append(text[:cut].strip())
        text = text[cut:].lstrip()
    return [f'({i}/{len(parts)})\n\n{part}' for i, part in enumerate(parts, 1)]


PROMPT = '''You are an expert LinkedIn SEO strategist and inbound lead-generation writer.
Write one polished LinkedIn post about the user's topic. Start with a strong, keyword-rich two-line hook. Provide practical, scannable insights, short paragraphs, and bullets where useful. Use a natural, professional voice. Finish with a low-friction comment or DM call to action and 3–5 relevant hashtags. Use Markdown bold and italic sparingly. Do not invent statistics, personal experiences, or credentials. Return only the post, without introductory commentary or code fences.'''

st.title('LinkedIn Post Agent')
st.caption('Turn a topic into a polished LinkedIn post.')
key = get_key()
if not key:
    st.error('Groq API key is missing. Add GROQ_API_KEY in Streamlit Secrets.')
    st.stop()

if 'draft' not in st.session_state:
    st.session_state.draft = ''

topic = st.text_input('Enter your topic', placeholder='e.g. How AI is transforming education')
if st.button('Generate LinkedIn Post', type='primary', use_container_width=True):
    if not topic.strip():
        st.warning('Please enter a topic first.')
    else:
        try:
            with st.spinner('Writing your LinkedIn post...'):
                response = Groq(api_key=key, timeout=60.0).chat.completions.create(model='openai/gpt-oss-120b', messages=[{'role':'system','content':PROMPT},{'role':'user','content':topic.strip()}], max_completion_tokens=4096)
                result = response.choices[0].message.content or ''
                if not result.strip():
                    st.error('Groq returned an empty post. Please try again.')
                else:
                    st.session_state.draft = format_for_linkedin(result)
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            st.error(f'Generation failed ({status or type(exc).__name__}). Check your Groq key, model access or quota and try again.')

if st.session_state.draft:
    st.divider()
    st.subheader('Your LinkedIn post')
    def reformat():
        st.session_state.draft = format_for_linkedin(st.session_state.draft)
    st.text_area('Edit your post', key='draft', height=420)
    formatted = format_for_linkedin(st.session_state.draft)
    count = len(formatted.encode('utf-16-le')) // 2
    st.caption(f'{len(formatted):,} characters | {count:,} UTF-16 units (conservative LinkedIn limit: 3,000)')
    st.button('Apply LinkedIn formatting', on_click=reformat)
    if formatted:
        parts = split_into_linkedin_chunks(formatted)
        if len(parts) > 1:
            st.info(f'Your draft is long. Copy and publish these {len(parts)} parts separately.')
        st.caption('Use the copy icon in the upper-right corner of each post below.')
        for i, part in enumerate(parts, 1):
            if len(parts) > 1:
                st.markdown(f'**Part {i} of {len(parts)}**')
            st.code(part, language=None, wrap_lines=True)
        st.link_button('Open LinkedIn to publish', 'https://www.linkedin.com/feed/', type='primary', use_container_width=True)
        st.caption('Copy your post, open LinkedIn, click Start a post, paste your text and publish. This app does not publish automatically.')
