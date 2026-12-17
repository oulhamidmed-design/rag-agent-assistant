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

# Grading as extraction: "copy the sentence that answers" is easier for a 3B model than a
# yes/no judgement. On the eval set, it kept 13/15 useful passages, against 8/15 for a yes/no
# prompt; the copied sentence is then checked against the passage in code.
GRADE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "On te donne une question et un extrait de document. Recopie mot pour mot la phrase de "
            "l'extrait qui répond à la question. Si aucune phrase de l'extrait ne répond, écris "
            "uniquement AUCUNE.",
        ),
        ("human", "Question : {question}\n\nExtrait :\n{document}\n\nPhrase qui répond :"),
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

STRICT_SUFFIX = (
    " Attention : ta réponse précédente contenait des informations absentes des extraits. "
    "N'utilise que ce qui est écrit dans les extraits."
)

NOT_FOUND = (
    "Je n'ai pas trouvé cette information dans les documents internes. "
    "Contactez le service concerné (RH ou support informatique) pour une réponse fiable."
)
