"""Prompts used by each node of the agent. The documents are in French, so are the prompts."""

from langchain_core.prompts import ChatPromptTemplate

REWRITE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu reformules la question d'un employé en une requête de recherche courte et précise "
            "pour un moteur de recherche sur les documents internes de l'entreprise. "
            "Garde les mots-clés métier. Réponds uniquement par la requête, sans phrase d'introduction.",
        ),
        (
            "human",
            "Question : {question}\n{feedback}Requête de recherche :",
        ),
    ]
)

GRADE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu évalues si un extrait de document aide à répondre à une question. "
            "Réponds uniquement par « oui » ou « non ».",
        ),
        ("human", "Question : {question}\n\nExtrait :\n{document}\n\nL'extrait est-il pertinent ?"),
    ]
)

GENERATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu es l'assistant interne de l'entreprise. Réponds à la question uniquement à partir "
            "des extraits fournis. Cite la source de chaque information entre crochets, par exemple "
            "[politique_teletravail.md]. Si les extraits ne contiennent pas la réponse, dis-le "
            "clairement au lieu d'inventer. Réponds en français, de façon concise.{strict}",
        ),
        ("human", "Extraits :\n{context}\n\nQuestion : {question}"),
    ]
)

VERIFY = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu vérifies qu'une réponse est entièrement justifiée par les extraits fournis. "
            "Réponds uniquement par « oui » si chaque affirmation est appuyée par les extraits, "
            "sinon « non ».",
        ),
        ("human", "Extraits :\n{context}\n\nRéponse :\n{answer}\n\nLa réponse est-elle justifiée ?"),
    ]
)

STRICT_SUFFIX = (
    " Attention : ta réponse précédente contenait des informations absentes des extraits. "
    "N'utilise que ce qui est écrit dans les extraits."
)

NOT_FOUND = (
    "Je n'ai pas trouvé cette information dans les documents internes. "
    "Contactez le service concerné (RH ou support informatique) pour une réponse fiable."
)
