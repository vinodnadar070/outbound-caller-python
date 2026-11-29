from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,      # <-- present here
    RunContext,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
)
async def entrypoint(ctx: JobContext) -> None:
    logger.info(f"connecting to room {ctx.room.name}")
    await ctx.connect()

    dial_info: dict[str, Any] = {}
    if ctx.job.metadata:
        try:
            dial_info = json.loads(ctx.job.metadata)
        except json.JSONDecodeError:
            logger.warning("ctx.job.metadata was not valid JSON; defaulting to empty dict")

    phone_number = dial_info.get("phone_number")
    prospect_name = dial_info.get("prospect_name", "there")
    company_name = dial_info.get("company_name", "your brand")

    # Explicitly pick one key to avoid the "Both ... are set" warning
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_api_key:
        logger.error("Neither GOOGLE_API_KEY nor GEMINI_API_KEY is set")
        ctx.shutdown()
        return

    # Load VAD off the event loop
    vad = await asyncio.to_thread(silero.VAD.load)

    agent = OutboundCaller(
        prospect_name=prospect_name,
        company_name=company_name,
        dial_info=dial_info,
    )

    session = AgentSession(
        vad=vad,
        llm=google.beta.realtime.RealtimeModel(
            model="<a-valid-live-model-from-models.list>",  # was gemini-3.8-live
            voice="Puck",
            temperature=0.7,
            api_key=google_api_key,
        ),
        turn_handling=TurnHandlingOptions(
            # min_endpointing_delay equivalent goes here
        ),
    )

    session_started = asyncio.create_task(
        session.start(
            agent=agent,
            room=ctx.room,
            room_options=RoomOptions(),  # replaces RoomInputOptions()
        )
    )

    if phone_number:
        if not outbound_trunk_id:
            logger.error("phone_number provided, but SIP_OUTBOUND_TRUNK_ID is not set")
            ctx.shutdown()
            return

        participant_identity = str(phone_number)
        try:
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=outbound_trunk_id,
                    sip_call_to=str(phone_number),
                    participant_identity=participant_identity,
                    wait_until_answered=True,
                )
            )
            await session_started
            participant = await ctx.wait_for_participant(identity=participant_identity)
            logger.info(f"participant joined: {participant.identity}")
            agent.set_participant(participant)
        except api.TwirpError as e:
            logger.error(
                f"error creating SIP participant: {e.message}, "
                f"SIP status: {e.metadata.get('sip_status_code')} "
                f"{e.metadata.get('sip_status')}"
            )
            ctx.shutdown()
    else:
        await session_started
        await session.generate_reply(
            instructions="Greet the user warmly and ask how you can help with 3D product visualization or commercial video."
        )
