import gradio as gr
import os
import time
from crewai import Agent, Task, Crew
from langchain_openai import ChatOpenAI

# Secure API key entry
os.getenv("OPENAI_API_KEY")  # Enter open ai api key

def analyze_investment(company_name, investment_amount):
    if not company_name.strip():
        return "❗ Please enter a company name."
    
    if not investment_amount.strip():
        investment_amount = "Not specified"

    # Show loading message with animation
    loading_messages = [
        "🚀 Initializing AI investment committee...",
        "📊 Financial Intelligence Agent analyzing company data...",
        "🛡️ Risk Assessment Agent evaluating potential risks...",
        "🎯 Market Intelligence Agent researching competitive landscape...",
        "💎 Valuation Expert Agent calculating fair value models...",
        "🏛️ Investment Committee synthesizing final recommendation...",
        "⚡ Generating comprehensive due diligence report..."
    ]
    
    # Start with loading message
    yield loading_messages[0]
    
    try:
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.2)

        # Show progressive loading messages
        for i, message in enumerate(loading_messages[1:], 1):
            time.sleep(10)  # Small delay for visual effect
            yield message

        # Specialized due diligence agents
        financial_analyst = Agent(
            role="Financial Due Diligence Analyst",
            goal=f"Conduct comprehensive financial analysis of {company_name} to assess investment viability",
            backstory="Senior financial analyst with 15+ years in investment banking and private equity. Expert in financial modeling, ratio analysis, and identifying financial red flags in potential investments.",
            llm=llm,
            verbose=False
        )

        risk_assessor = Agent(
            role="Investment Risk Analyst",
            goal=f"Identify and evaluate all investment risks associated with {company_name}",
            backstory="Risk management specialist with expertise in market risk, operational risk, and regulatory compliance. Previously worked at major hedge funds and consulting firms.",
            llm=llm,
            verbose=False
        )

        market_evaluator = Agent(
            role="Market & Competitive Analyst",
            goal=f"Assess {company_name}'s market position, growth potential, and competitive landscape",
            backstory="Market research expert with deep experience in industry analysis, competitive positioning, and growth forecasting for investment decisions.",
            llm=llm,
            verbose=False
        )

        valuation_expert = Agent(
            role="Valuation Specialist",
            goal=f"Determine fair valuation range and investment terms for {company_name}",
            backstory="Corporate finance expert specializing in company valuations, deal structuring, and investment recommendations. Former investment banker with M&A experience.",
            llm=llm,
            verbose=False
        )

        # Investment committee supervisor
        investment_committee = Agent(
            role="Investment Committee Chair",
            goal="Synthesize all due diligence findings into final investment recommendation",
            backstory="Senior investment professional with 20+ years experience leading investment committees at top-tier funds. Expert at making go/no-go investment decisions based on comprehensive analysis.",
            llm=llm,
            verbose=False
        )

        # Due diligence tasks
        financial_analysis = Task(
            description=f"""
            Conduct comprehensive financial due diligence on {company_name}:
            
            1. FINANCIAL HEALTH ASSESSMENT:
               - Revenue growth trends and sustainability
               - Profitability margins and efficiency ratios
               - Cash flow analysis (operating, free cash flow)
               - Debt levels and capital structure
               - Working capital management
            
            2. FINANCIAL RED FLAGS:
               - Accounting irregularities or concerns
               - Declining margins or deteriorating metrics
               - Cash flow vs earnings discrepancies
               - Excessive debt or liquidity issues
            
            3. FINANCIAL PROJECTIONS:
               - Revenue growth potential
               - Margin improvement opportunities
               - Capital requirements for growth
            
            Provide quantitative analysis with specific financial metrics where possible.
            """,
            expected_output="Detailed financial health assessment with key metrics, red flags, and growth projections",
            agent=financial_analyst
        )

        risk_assessment = Task(
            description=f"""
            Conduct comprehensive risk assessment for investing in {company_name}:
            
            1. BUSINESS RISKS:
               - Market concentration and customer dependence
               - Technology obsolescence risks
               - Key person dependency
               - Operational scalability challenges
            
            2. MARKET RISKS:
               - Industry cyclicality and trends
               - Regulatory and compliance risks
               - Economic sensitivity
               - Competitive threats
            
            3. INVESTMENT-SPECIFIC RISKS:
               - Liquidity and exit risks
               - Management team quality and track record
               - Corporate governance issues
               - Integration complexity (if applicable)
            
            Assign risk levels (High/Medium/Low) for each category.
            """,
            expected_output="Comprehensive risk analysis with categorized risk levels and mitigation strategies",
            agent=risk_assessor
        )

        market_analysis = Task(
            description=f"""
            Evaluate {company_name}'s market opportunity and competitive position:
            
            1. MARKET OPPORTUNITY:
               - Total addressable market (TAM) size and growth
               - Market trends and dynamics
               - Customer needs and demand drivers
               - Barriers to entry and market maturity
            
            2. COMPETITIVE POSITION:
               - Market share and positioning
               - Competitive advantages and moats
               - Key competitors and their strengths
               - Differentiation factors
            
            3. GROWTH POTENTIAL:
               - Expansion opportunities (geographic, product, customer)
               - Scalability of business model
               - Innovation pipeline and R&D capabilities
               - Partnership and acquisition opportunities
            
            Assess growth prospects and competitive sustainability.
            """,
            expected_output="Market opportunity assessment with competitive analysis and growth potential evaluation",
            agent=market_evaluator
        )

        valuation_analysis = Task(
            description=f"""
            Determine fair valuation and investment terms for {company_name}:
            
            Investment Amount Consideration: {investment_amount}
            
            1. VALUATION METHODS:
               - Comparable company analysis (trading multiples)
               - Precedent transaction analysis
               - Discounted cash flow (DCF) modeling
               - Asset-based valuation (if applicable)
            
            2. VALUATION RANGE:
               - Base case, upside, and downside scenarios
               - Key valuation drivers and sensitivities
               - Multiple expansion/contraction potential
            
            3. INVESTMENT TERMS:
               - Recommended ownership percentage
               - Suggested investment structure
               - Valuation justification
               - Expected returns and exit timeline
            
            Provide specific valuation range and investment recommendation.
            """,
            expected_output="Comprehensive valuation analysis with recommended investment terms and return projections",
            agent=valuation_expert,
            context=[financial_analysis, market_analysis]
        )

        # Final investment decision
        investment_decision = Task(
            description=f"""
            Create final investment recommendation for {company_name} based on all due diligence findings:
            
            INVESTMENT COMMITTEE DECISION FRAMEWORK:
            
            1. EXECUTIVE SUMMARY:
               - Investment thesis (2-3 key points)
               - Recommended action: INVEST / PASS / CONDITIONAL
               - Investment amount and terms
               - Expected returns and timeline
            
            2. KEY FINDINGS SYNTHESIS:
               - Financial strengths and concerns
               - Critical risk factors
               - Market opportunity assessment
               - Valuation conclusion
            
            3. INVESTMENT RECOMMENDATION:
               - Go/No-Go decision with rationale
               - Recommended investment structure
               - Key conditions or requirements
               - Due diligence items to address
            
            4. RISK-ADJUSTED RETURNS:
               - Expected IRR/multiple scenarios
               - Risk score (1-10 scale)
               - Exit strategy considerations
            
            5. NEXT STEPS:
               - Immediate actions required
               - Additional due diligence needed
               - Timeline for investment decision
            
            Provide clear, actionable investment committee recommendation.
            """,
            expected_output="Executive investment committee report with clear recommendation, rationale, and next steps",
            agent=investment_committee,
            context=[financial_analysis, risk_assessment, market_analysis, valuation_analysis]
        )

        # Create investment due diligence crew
        crew = Crew(
            agents=[financial_analyst, risk_assessor, market_evaluator, valuation_expert, investment_committee],
            tasks=[financial_analysis, risk_assessment, market_analysis, valuation_analysis, investment_decision],
            verbose=False,
            process="sequential"
        )

        # Show final processing message
        yield "🎯 AI agents collaborating on final analysis..."
        
        result = crew.kickoff()
        yield str(result)

    except Exception as e:
        yield f"❌ Due diligence analysis failed: {str(e)}"

def create_gradio_interface():
    # Premium dark theme with animations and modern effects
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    .gradio-container {
        max-width: 1200px !important;
        margin: 0 auto !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background: radial-gradient(ellipse at top, #0f172a 0%, #020617 100%) !important;
        color: #ffffff !important;
        min-height: 100vh !important;
        position: relative !important;
    }
    
    /* Animated background elements */
    .gradio-container::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: 
            radial-gradient(circle at 20% 30%, rgba(16, 185, 129, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 80% 70%, rgba(59, 130, 246, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 50% 10%, rgba(168, 85, 247, 0.1) 0%, transparent 50%);
        pointer-events: none;
        z-index: 0;
    }
    
    .main-content {
        position: relative;
        z-index: 1;
    }
    
    .main-header {
        text-align: center !important;
        padding: 5rem 0 3rem 0 !important;
        position: relative !important;
    }
    
    .title {
        font-size: 4.5rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #ffffff 0%, #10b981 50%, #3b82f6 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        margin: 0 0 1.5rem 0 !important;
        letter-spacing: -0.03em !important;
        text-shadow: 0 0 40px rgba(16, 185, 129, 0.3) !important;
        animation: glow 2s ease-in-out infinite alternate !important;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 20px rgba(16, 185, 129, 0.3)); }
        to { filter: drop-shadow(0 0 30px rgba(16, 185, 129, 0.5)); }
    }
    
    .subtitle {
        font-size: 1.8rem !important;
        font-weight: 600 !important;
        color: #e2e8f0 !important;
        margin-bottom: 1rem !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3) !important;
    }
    
    .description {
        font-size: 1.3rem !important;
        color: #94a3b8 !important;
        max-width: 900px !important;
        margin: 0 auto 3rem auto !important;
        line-height: 1.7 !important;
        font-weight: 400 !important;
    }
    
    .agent-grid {
        background: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(30, 41, 59, 0.5) !important;
        border-radius: 24px !important;
        padding: 2.5rem !important;
        margin-bottom: 3rem !important;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
        position: relative !important;
        overflow: hidden !important;
    }
    
    .agent-grid::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(16, 185, 129, 0.5), transparent);
    }
    
    .agent-card {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(10px) !important;
        padding: 1.5rem !important;
        border-radius: 16px !important;
        border: 1px solid rgba(30, 41, 59, 0.3) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        position: relative !important;
        overflow: hidden !important;
    }
    
    .agent-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(59, 130, 246, 0.1));
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .agent-card:hover {
        transform: translateY(-8px) !important;
        border-color: rgba(16, 185, 129, 0.5) !important;
        box-shadow: 0 20px 40px rgba(16, 185, 129, 0.2) !important;
    }
    
    .agent-card:hover::before {
        opacity: 1;
    }
    
    .agent-icon {
        font-size: 2rem !important;
        margin-bottom: 1rem !important;
        display: block !important;
    }
    
    .agent-title {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        margin-bottom: 0.75rem !important;
        position: relative !important;
        z-index: 1 !important;
    }
    
    .agent-desc {
        color: #94a3b8 !important;
        font-size: 0.95rem !important;
        line-height: 1.5 !important;
        position: relative !important;
        z-index: 1 !important;
    }
    
    .input-container {
        background: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(30, 41, 59, 0.5) !important;
        border-radius: 24px !important;
        padding: 3rem !important;
        margin-bottom: 3rem !important;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
        position: relative !important;
    }
    
    .gr-textbox {
        background: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(10px) !important;
        border: 2px solid rgba(30, 41, 59, 0.5) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        font-size: 1.1rem !important;
        color: #ffffff !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        font-weight: 500 !important;
    }
    
    .gr-textbox:focus {
        border-color: #10b981 !important;
        outline: none !important;
        box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.15), 0 0 20px rgba(16, 185, 129, 0.3) !important;
        transform: translateY(-2px) !important;
    }
    
    .gr-button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 1.5rem 3rem !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 1.2rem !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
        margin-top: 2rem !important;
        position: relative !important;
        overflow: hidden !important;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.3) !important;
    }
    
    .gr-button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .gr-button:hover {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        transform: translateY(-3px) !important;
        box-shadow: 0 15px 35px rgba(16, 185, 129, 0.4) !important;
    }
    
    .gr-button:hover::before {
        left: 100%;
    }
    
    .output-container {
        background: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(30, 41, 59, 0.5) !important;
        border-radius: 24px !important;
        padding: 3rem !important;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5) !important;
    }
    
    .output-container textarea {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(30, 41, 59, 0.3) !important;
        border-radius: 16px !important;
        color: #ffffff !important;
        font-family: 'SF Mono', Monaco, 'Cascadia Code', monospace !important;
        font-size: 0.95rem !important;
        line-height: 1.7 !important;
        padding: 1.5rem !important;
    }
    
    .examples-container {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(15px) !important;
        border: 1px solid rgba(30, 41, 59, 0.3) !important;
        border-radius: 20px !important;
        padding: 2rem !important;
        margin-top: 2rem !important;
    }
    
    .gr-examples .gr-button {
        background: rgba(30, 41, 59, 0.8) !important;
        backdrop-filter: blur(10px) !important;
        color: #94a3b8 !important;
        border: 1px solid rgba(51, 65, 85, 0.5) !important;
        font-size: 0.9rem !important;
        padding: 1rem 1.5rem !important;
        margin: 0.5rem !important;
        border-radius: 12px !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        box-shadow: none !important;
    }
    
    .gr-examples .gr-button:hover {
        background: rgba(16, 185, 129, 0.2) !important;
        color: #ffffff !important;
        border-color: rgba(16, 185, 129, 0.5) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.2) !important;
    }
    
    .footer {
        text-align: center !important;
        padding: 4rem 0 2rem 0 !important;
        color: #64748b !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
        border-top: 1px solid rgba(30, 41, 59, 0.3) !important;
        margin-top: 4rem !important;
        background: rgba(15, 23, 42, 0.3) !important;
        backdrop-filter: blur(10px) !important;
    }
    
    /* Dark theme overrides */
    .gr-form, .gr-box {
        background: transparent !important;
        border: none !important;
    }
    
    label {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* Loading animation */
    @keyframes shimmer {
        0% { background-position: -1000px 0; }
        100% { background-position: 1000px 0; }
    }
    
    .loading {
        background: linear-gradient(90deg, rgba(15, 23, 42, 0.8) 25%, rgba(30, 41, 59, 0.8) 50%, rgba(15, 23, 42, 0.8) 75%);
        background-size: 1000px 100%;
        animation: shimmer 2s infinite;
    }
    
    /* Mobile responsiveness */
    @media (max-width: 768px) {
        .title { font-size: 3rem !important; }
        .subtitle { font-size: 1.4rem !important; }
        .description { font-size: 1.1rem !important; }
        .input-container, .output-container, .agent-grid { padding: 1.5rem !important; }
        .gr-button { font-size: 1.1rem !important; padding: 1.2rem 2rem !important; }
    }
    """
    
    with gr.Blocks(css=custom_css, title="InvestIQ | AI Investment Due Diligence", theme=gr.themes.Default()) as interface:
        
        with gr.Column(elem_classes="main-content"):
            # Premium Header
            gr.HTML("""
                <div class="main-header">
                    <h1 class="title">InvestIQ</h1>
                    <p class="subtitle">Next-Generation Investment Intelligence</p>
                    <p class="description">
                        Transform your investment process with our AI-powered due diligence engine. Get comprehensive 
                        financial analysis, risk assessment, market evaluation, and valuation recommendations 
                        that typically take weeks — delivered in minutes with institutional-grade accuracy.
                    </p>
                </div>
            """)
            
            # Premium AI Agents Grid
            gr.HTML("""
                <div class="agent-grid">
                    <h3 style="color: #ffffff; margin: 0 0 2rem 0; font-size: 1.5rem; font-weight: 700; text-align: center;">
                        🧠 Elite AI Investment Team
                    </h3>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.5rem;">
                        <div class="agent-card">
                            <span class="agent-icon">📊</span>
                            <div class="agent-title">Financial Intelligence Agent</div>
                            <div class="agent-desc">Deep financial health analysis, cash flow modeling, and growth trajectory assessment</div>
                        </div>
                        <div class="agent-card">
                            <span class="agent-icon">🛡️</span>
                            <div class="agent-title">Risk Assessment Agent</div>
                            <div class="agent-desc">Advanced risk profiling, red flag detection, and scenario stress testing</div>
                        </div>
                        <div class="agent-card">
                            <span class="agent-icon">🎯</span>
                            <div class="agent-title">Market Intelligence Agent</div>
                            <div class="agent-desc">Competitive landscape analysis, market positioning, and opportunity sizing</div>
                        </div>
                        <div class="agent-card">
                            <span class="agent-icon">💎</span>
                            <div class="agent-title">Valuation Expert Agent</div>
                            <div class="agent-desc">Multi-model valuation analysis, fair value determination, and deal structuring</div>
                        </div>
                        <div class="agent-card" style="grid-column: 1 / -1;">
                            <span class="agent-icon">🏛️</span>
                            <div class="agent-title">Investment Committee AI</div>
                            <div class="agent-desc">Synthesizes all intelligence into actionable investment recommendations with clear go/no-go decisions</div>
                        </div>
                    </div>
                </div>
            """)
            
            # Premium Input Section
            with gr.Column(elem_classes="input-container"):
                gr.HTML("""
                    <h3 style="color: #ffffff; margin: 0 0 2rem 0; font-size: 1.3rem; font-weight: 700; text-align: center;">
                        ⚡ Generate Professional Due Diligence Report
                    </h3>
                """)
                with gr.Row():
                    with gr.Column(scale=3):
                        company_input = gr.Textbox(
                            label="🏢 Target Company",
                            placeholder="Enter company name (e.g., Tesla, Stripe, SpaceX...)",
                            lines=1
                        )
                    with gr.Column(scale=2):
                        investment_amount = gr.Textbox(
                            label="💰 Investment Amount",
                            placeholder="e.g., $1M, $10M, $50M...",
                            lines=1
                        )
                
                analyze_btn = gr.Button("🚀 Generate Elite Due Diligence Report", variant="primary")
            
            # Premium Output Section
            with gr.Column(elem_classes="output-container"):
                output = gr.Textbox(
                    label="📋 Professional Investment Due Diligence Report",
                    lines=35,
                    show_copy_button=True,
                    placeholder="""🎯 Your comprehensive investment analysis will appear here...\n\n📊 EXECUTIVE SUMMARY & RECOMMENDATION\n• Investment thesis and final recommendation\n• Key value drivers and growth catalysts\n• Deal structure and terms optimization\n\n💰 FINANCIAL INTELLIGENCE\n• Revenue quality and growth sustainability\n• Profitability analysis and margin trends\n• Cash flow generation and capital efficiency\n• Balance sheet strength and liquidity\n\n🛡️ RISK ASSESSMENT\n• Business and operational risk factors\n• Market and competitive threats\n• Financial and liquidity risks\n• Regulatory and compliance considerations\n\n🎯 MARKET OPPORTUNITY\n• Total addressable market analysis\n• Competitive positioning assessment\n• Market share and growth potential\n• Strategic advantages and moats\n\n💎 VALUATION ANALYSIS\n• Multi-methodology valuation range\n• Comparable company analysis\n• DCF and intrinsic value models\n• Investment terms and pricing\n\n🏛️ INVESTMENT COMMITTEE DECISION\n• Final go/no-go recommendation\n• Key decision factors and rationale\n• Risk-adjusted return expectations\n• Portfolio fit and strategic value\n\nEnter a company name above and click the button to begin your professional analysis.""",
                    show_label=True
                )
            
            # Premium Examples
            with gr.Column(elem_classes="examples-container"):
                gr.Examples(
                    examples=[
                        ["Tesla", "$25M"], 
                        ["Stripe", "$15M"], 
                        ["SpaceX", "$50M"], 
                        ["Airbnb", "$20M"], 
                        ["Palantir", "$30M"], 
                        ["Snowflake", "$40M"],
                        ["OpenAI", "$100M"],
                        ["Databricks", "$75M"]
                    ],
                    inputs=[company_input, investment_amount],
                    label="🎯 Professional Investment Analysis Examples"
                )
            
            # Premium Footer
            gr.HTML("""
                <div class="footer">
                    <div style="margin-bottom: 1rem;">
                        <strong>InvestIQ</strong> • Elite AI Investment Intelligence Platform
                    </div>
                    <div style="font-size: 0.9rem; color: #64748b;">
                        Institutional-grade due diligence • Multi-agent AI architecture • Professional investment analysis
                    </div>
                </div>
            """)
        
        # Event Handlers with streaming
        analyze_btn.click(
            fn=analyze_investment,
            inputs=[company_input, investment_amount],
            outputs=output,
            show_progress=True
        )
        
        company_input.submit(
            fn=analyze_investment,
            inputs=[company_input, investment_amount],
            outputs=output,
            show_progress=True
        )
    
    return interface

# Launch the application
if __name__ == "__main__":
    app = create_gradio_interface()
    app.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860,
        show_api=False,
        favicon_path=None,
        app_kwargs={"docs_url": None, "redoc_url": None}
    )