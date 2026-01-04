import google.generativeai as genai
import wikipediaapi

class FactChecker:
    def __init__(self, api_key=""):
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.gemini = genai.GenerativeModel("models/gemma-3n-e2b-it")

        # Configure Wikipedia with proper User-Agent
        self.wiki = wikipediaapi.Wikipedia(
            language='en',
            user_agent="FakeNewsDetectorBot/1.0 (aniruddha@example.com)"
        )

    def check_fact(self, claim):
        prompt = f"Fact-check the following statement. Respond with only one word verdict ('Real' or 'Fake') and then provide a short explanation:\n\n\"{claim}\""
        exp=f"Explain briefly (in 100 words)why the following statement is real or fake. {claim}"
        src=f"mention the sources of information"
        # Try Gemini
        try:
            response = self.gemini.generate_content(prompt)
            expl=self.gemini.generate_content(exp)
            sourc=self.gemini.generate_content(src)
            text = response.text.strip()

            # Parse Gemini response
            if text:
                lines = text.splitlines()
                verdict = ""
                explanation = ""

                for line in lines:
                    if "real" in line.lower():
                        verdict = "real"
                    elif "fake" in line.lower():
                        verdict = "fake"
                    if not explanation:
                        explanation = line  # crude fallback

                return {
                    "verdict": verdict,
                    "reason": expl.candidates[0].content.parts[0].text.strip(),
                    "source": sourc
                }
        except Exception as e:
            print(f"⚠️ Gemini failed: {e}")

        # Fallback to Wikipedia
        try:
            search_term = claim.split()[0]
            page = self.wiki.page(search_term)
            if page.exists():
                return {
                    "verdict": "unknown",
                    "reason": page.summary[:1000],
                    "source": "wikipedia"
                }
            else:
                return {
                    "verdict": "unknown",
                    "reason": "No relevant Wikipedia page found.",
                    "source": "wikipedia"
                }
        except Exception as we:
            return {
                "verdict": "error",
                "reason": str(we),
                "source": "wikipedia"
            }

