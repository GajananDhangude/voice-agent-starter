import logging
from dotenv import load_dotenv

load_dotenv()

from livekit import agents
from livekit.agents import AgentServer, AgentSession, Agent, inference, room_io, TurnHandlingOptions , JobContext
from livekit.plugins import noise_cancellation , silero , groq ,google
from livekit.agents.metrics import LLMMetrics, STTMetrics, TTSMetrics, EOUMetrics
import asyncio



class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a Helpful Interview Agent that prepares students for their interviews. one question at a time(max 2 to 3 sentense.)
""",
        )

server = AgentServer()

@server.rtc_session()
async def my_agent(ctx:JobContext):
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3"),
        llm=groq.LLM(
            model="openai/gpt-oss-120b",
            temperature=0.4
        ),
        tts=inference.TTS(
            model="cartesia/sonic-3"
        ),
        vad=silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector()
        )
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),
            ),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)