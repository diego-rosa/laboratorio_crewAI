import google.generativeai as genai
#from langchain_google_genai import ChatGoogleGenerativeAI
from crewai import Agent, Task, Crew, Process, LLM
import os

# ========================================
# CONFIGURAÇÃO GERAL
# ========================================
os.environ["GOOGLE_API_KEY"] = "Minha senha aqui" # Aqui coloco a minha chave

llm = LLM(
    model='gemini/gemini-2.5-flash', # Estou usando uma licença do Google Gemini AI Pro(Particular), por isso estou usando a versão 2.5-flash
    verbose=True,
    temperature=0.4,
    api_key=os.environ.get("GOOGLE_API_KEY")
)

# ========================================
# DEFINIÇÃO DOS AGENTES - Nesta Seção eu consigo descrever o papel(role), meta(goal) e esperiencia(backstory) de cada agente criado.
# ========================================

gestor_ti = Agent(
    role="Gestor de TI",
    goal="Planejar a infraestrutura tecnológica e as ferramentas necessárias para implementar soluções de IA na capacitação de funcionários.",
    backstory="Gestor de Tecnologia da Informação com experiência em sistemas corporativos, segurança de dados e transformação digital.",
    verbose=True,
    llm=llm
)

especialista_ia = Agent(
    role="Especialista em Inteligência Artificial",
    goal="Propor soluções baseadas em IA para personalizar treinamentos e otimizar o aprendizado dos colaboradores.",
    backstory="Cientista de dados com experiência em sistemas de recomendação, análise de comportamento e aprendizado personalizado.",
    verbose=True,
    llm=llm
)

pedagogo = Agent(
    role="Pedagogo Corporativo",
    goal="Desenvolver uma metodologia de ensino que integre a IA ao processo de aprendizagem de forma ética, inclusiva e eficaz.",
    backstory="Pedagogo especializado em educação corporativa e design instrucional, com foco em metodologias ativas e aprendizagem contínua.",
    verbose=True,
    llm=llm
)

# ========================================
# TAREFAS ATRIBUÍDAS - Aqui eu estou descrevendo o que cada tarefa(task) devera realizar 
# ========================================

tarefa_ti = Task(
    description=(
        "Elabore um plano de infraestrutura tecnológica para implementar ferramentas de IA nos treinamentos corporativos. "
        "Inclua recomendações de plataformas, requisitos de segurança, armazenamento de dados, e integração com sistemas internos."
    ),
    expected_output="Plano de infraestrutura de TI detalhado, com lista de ferramentas, requisitos e cronograma de implantação.",
    agent=gestor_ti
)

tarefa_ia = Task(
    description=(
        "Crie uma proposta técnica que descreva como a IA pode personalizar os treinamentos dos funcionários. "
        "Inclua exemplos de uso de chatbots, tutores inteligentes, análise de desempenho e recomendação de conteúdo."
    ),
    expected_output="Documento técnico com casos de uso de IA, benefícios esperados e limitações.",
    agent=especialista_ia
)

tarefa_pedagogica = Task(
    description=(
        "Com base nas contribuições do Gestor de TI e do Especialista em IA, desenvolva um plano pedagógico integrando as tecnologias propostas. "
        "Inclua metodologia de ensino, avaliação de aprendizagem, ética no uso de IA e estratégias de engajamento."
    ),
    expected_output="Plano pedagógico completo e alinhado às recomendações técnicas e estratégicas.",
    agent=pedagogo
)

# ========================================
# CRIAÇÃO DA CREW - Nesta parte implemento a execução do Crew
# ========================================

crew = Crew(
    agents=[gestor_ti, especialista_ia, pedagogo],
    tasks=[tarefa_ti, tarefa_ia, tarefa_pedagogica],
    process=Process.sequential,  # fluxo sequencial: TI -> IA -> Pedagogia
    verbose=True
)

# ========================================
# EXECUÇÃO
# ========================================

resultado = crew.kickoff()

print("\n===== RESULTADO FINAL =====")
print(resultado)
print("-----------------------------")
