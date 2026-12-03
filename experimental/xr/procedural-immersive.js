/* PulmoSIMU · Procedural Immersive XR
 * Three.js r147 projection-layer-capable classic-script adapter for the ORIGINAL PNEUMO·VR scene.
 * The original mGrp, lobar geometry, pathology and scope functions remain the
 * sole source of truth. No second anatomy, procedural state, or tissue solver.
 * Physical scale is a COMFORT DISPLAY scale, not calibrated patient anatomy.
 */
(function(global){
'use strict';
function install(ctx){
  const {THREE,scene,rBro,rExt,camScope,mGrp,vrCam,scope,CFG,
    SEGS,SEG_MAP,pathCurves,patientData,getMeshMode,getAnatomyMeshes,
    getPatientAudit,getCTStudy,getMmPerSceneUnit,getScopeDiameterMm,getReferenceFocus,
    setClinMode,getClinMode,fireAction,enterBranch:sourceEnterBranch,advance:sourceAdvance,retract:sourceRetract,hideBranchSel,
    updateScope,onResize,showToast,getExtIdle,setExtIdle}=ctx;
  if(!THREE||!scene||!rBro||!mGrp||!scope)throw Error('Procedural XR bridge missing original clinical engine');
  if(!global.PulmoXRSessionHealth?.createSessionHealth)
    throw Error('XR-09 local session health runtime missing');
  if(!global.PulmoXRRemoteTarget?.pick)
    throw Error('XR-10 triangle-backed remote aiming runtime missing');
  if(!global.PulmoXRInteractionMath?.clampScale)
    throw Error('XR-11 world-space manipulation limits missing');
  if(!global.PulmoXRSpatialTarget?.choose)
    throw Error('XR-12 deterministic menu/anatomy input router missing');
  if(!global.PulmoXRStagePresence?.create)
    throw Error('XR-13 spatial architecture runtime missing');
  if(!global.PulmoXRProcedureGuide?.describe)
    throw Error('XR-14 airway guidance runtime missing');
  if(!global.PulmoXRViewHistory?.create)
    throw Error('XR-15 reversible anatomy transform runtime missing');
  if(!global.PulmoXRBronchoscopyStation?.create)
    throw Error('XR-16 procedure station and instrument kinematics unavailable');
  if(!global.PulmoXRCapabilities?.create)
    throw Error('XR-17A capability-negotiated XR runtime unavailable');
  if(!global.PulmoXRMRPlacement?.create)
    throw Error('XR-17B spatial MR placement runtime unavailable');
  if(!global.PulmoXRInstrumentReplay?.create||!global.PulmoXRInstrumentBench?.assess)
    throw Error('XR-17C read-only measured instrument review unavailable');
  if(!global.PulmoXRDisplayPath?.create)
    throw Error('XR-17C display compositor assessment unavailable');
  if(!global.PulmoXRTrackedToolProxy?.create)
    throw Error('XR-17C right-controller tracked visual instrument proxy unavailable');
  const limits=global.PulmoXRInteractionMath;
  const health=global.PulmoXRSessionHealth.createSessionHealth();
  const station=global.PulmoXRBronchoscopyStation.create();
  const xrCapabilities=global.PulmoXRCapabilities.create({xr:navigator.xr||null});
  const mrPlacement=global.PulmoXRMRPlacement.create();
  const replay=global.PulmoXRInstrumentReplay.create({
    assess:global.PulmoXRInstrumentBench.assess
  });
  const measuredReplay=global.PulmoMeasuredReplay.create(),computedReview=global.PulmoComputedPhysiologyReview.create();let measuredLoadEpoch=0,measuredReturnPage='research',computedEpoch=0;
  const displayPath=global.PulmoXRDisplayPath.create({
    bindingConstructor:global.XRWebGLBinding||null
  });
  const nativeQuad=global.PulmoXRNativeQuad?.create();
  const toolProxy=global.PulmoXRTrackedToolProxy.create();
  const spatialCal=global.PulmoXRSpatialCalibration.create(),spatialVisual=global.PulmoXRSpatialCalibration.createVisual(THREE,scene),planeMask=global.PulmoXRSpatialCalibration.createOccluder(THREE,scene);
  let calibrationPose=null,calibrationCaptureAt=-Infinity,calibrationSpace=null,benchAligned=false,planeMaskEnabled=false,showPassiveProxy=false,spatialFinal=null;
  function clearSpatialCalibration(){calibrationSpace?.removeEventListener?.('reset',onCalibrationSpaceReset);spatialCal.reset();spatialVisual.hide();planeMask.clear();calibrationPose=null;calibrationSpace=null;benchAligned=false;showPassiveProxy=false;}
  function onCalibrationSpaceReset(){if(benchAligned){invalidateBench();mGrp.visible=false;placed=false;}clearSpatialCalibration();}
  function observeCalibration(frame){const space=rBro.xr.getReferenceSpace();if(calibrationSpace&&space!==calibrationSpace){if(benchAligned){invalidateBench();mGrp.visible=false;placed=false;}clearSpatialCalibration();}if(space&&space!==calibrationSpace){calibrationSpace=space;space.addEventListener?.('reset',onCalibrationSpaceReset);}const source=Array.from(rBro.xr.getSession()?.inputSources||[]).find(s=>s.handedness==='right'&&!s.hand&&s.gripSpace);const p=source&&frame?.getPose(source.gripSpace,space)?.transform;calibrationPose=p&&[p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w].every(Number.isFinite)?{position:[p.position.x,p.position.y,p.position.z],orientation:[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]}:null;spatialVisual.update(calibrationPose,spatialCal,showPassiveProxy||menuPage==='spatial-cal'||benchAligned);planeMask.step(frame,space,xrPresentation==='ar'&&planeMaskEnabled);}
  function alignBench(){const j=spatialCal.jig();if(!j||xrPresentation!=='ar'||mode!=='anatomy'||getMeshMode()!=='reference'||!viewerValid){grabFeedback='MR REFERENCE ANATOMY AND VERIFIED JIG LANDMARKS REQUIRED';return false;}release(0);release(1);if(inspectMode)setInspection(false);summonGeneration++;summonTween=null;mrPlacement.preview();mrAnchorFault=false;const bounds=sourceBounds(),scale=getMmPerSceneUnit()/1000;if(!Number.isFinite(scale)||scale<=0||scale>.5)return false;boundsCache=bounds;const q=new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(...j.basis.map(v=>new THREE.Vector3(...v))));mGrp.quaternion.copy(q);mGrp.scale.setScalar(scale);const center=new THREE.Vector3(...j.origin).add(new THREE.Vector3(.10,bounds.size.y*scale*.5+.025,.075).applyQuaternion(q));mGrp.position.copy(center).sub(bounds.center.clone().multiplyScalar(scale).applyQuaternion(q));mGrp.visible=true;mGrp.updateMatrixWorld(true);placed=true;benchAligned=true;scaleMode='manual-reference-jig';positionPanels();grabFeedback='MANUAL JIG ALIGNMENT / REFERENCE ONLY';return true;}
  function invalidateBench(){if(!benchAligned)return;benchAligned=false;scaleMode='unregistered-preview';if(xrPresentation==='ar')mrPlacement.preview();}

  const videoScope=global.PulmoXRVideoScope.createVisual(THREE);
  const deviceLab=global.PulmoXRDeviceLab;
  const spatialUI=global.PulmoXRSpatialUI,uiPaintCache=spatialUI.createPaintCache();let controlTypography={};
  function recordControl(name,result){if(!result)return;const s=controlTypography[name]||{minimumFontPx:Infinity,labels:0,truncated:0};s.minimumFontPx=Math.min(s.minimumFontPx,result.fontPx);s.labels++;s.truncated+=Number(result.truncated);controlTypography[name]=s;}
  const spatialGeometry=global.PulmoXRSpatialGeometry;
  const spatialExperience=global.PulmoXRSpatialExperience;
  let researchSnapshot=null,researchCanvas=null,researchLoadEpoch=0;
  const reviewEngine=global.PulmoXRSessionReview,localRecording=reviewEngine.create();let reviewPacket=null,reviewIndex=0,reviewPlaying=false,reviewStart=0,reviewBase=0,reviewCanvas=null,reviewEpoch=0,localShare=null,localShareCode=null,shareLast=-Infinity;
  function stopLocalShare(){try{localShare?.postMessage({type:'ended',source:reviewEngine.source});localShare?.close();}catch{}localShare=null;localShareCode=null;}
  function beginLocalShare(){if(!localRecording.snapshot().running||typeof BroadcastChannel!=='function'){grabFeedback='START RECORDING / LOCAL OBSERVER SUPPORT REQUIRED';return;}stopLocalShare();try{localShareCode=Array.from(crypto.getRandomValues(new Uint8Array(6)),x=>x.toString(16).padStart(2,'0')).join('');localShare=new BroadcastChannel('pulmosimu-review-'+localShareCode);shareLast=-Infinity;grabFeedback='LOCAL OBSERVER CODE '+localShareCode;}catch{stopLocalShare();grabFeedback='LOCAL OBSERVER UNAVAILABLE';}}
  function stopRecording(why='STOPPED'){localRecording.stop(why);stopLocalShare();}
  function observeRecording(frame,time){if(!localRecording.snapshot().running)return;if(!viewerValid||mode!=='procedure'||getMeshMode()!=='reference'||xrPresentation!=='vr'){localRecording.suspend();return;}const session=rBro.xr.getSession(),space=rBro.xr.getReferenceSpace(),R=new THREE.Vector3().crossVectors(forward,new THREE.Vector3(0,1,0)).normalize();const hand=side=>{const sample=handSamples[side]?.points?.wrist;let p=sample?new THREE.Vector3(...sample):null,kind='HAND_WRIST',grip=side==='right'?handHeld:handGrasped[0];if(!p){const src=Array.from(session?.inputSources||[]).find(s=>s.handedness===side&&!s.hand&&s.gripSpace),pos=src&&frame?.getPose(src.gripSpace,space)?.transform?.position;if(!pos)return null;p=new THREE.Vector3(pos.x,pos.y,pos.z);kind='CONTROLLER_GRIP';grip=!!src.gamepad?.buttons?.[1]?.pressed;}const d=p.sub(head);return {kind,relative_m:[d.dot(R),d.y,-d.dot(forward)],grip:!!grip};};const eb=ebusProbe.snapshot(),row=localRecording.observe(time,{segment:scope.segId,t:scope.t,tip_mm:scope.pos.toArray().map(v=>v*getMmPerSceneUnit()),roll_rad:((scope.roll+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI)-Math.PI,deflection:[scope.deflH,scope.deflV],left:hand('left'),right:hand('right'),risk:hapticEvidence.risk??null,ebus:eb.mode,probe_mm:eb.extensionMm});if(row&&localShare&&time-shareLast>=500){shareLast=time;try{localShare.postMessage({type:'sample',source:reviewEngine.source,sample:row});}catch{stopLocalShare();}}if(!localRecording.snapshot().running){stopLocalShare();const packet=localRecording.packet();if(packet)loadRecordedReview(packet);}}
  function loadRecordedReview(packet){reviewPacket=packet;reviewIndex=0;reviewPlaying=false;if(!reviewCanvas){reviewCanvas=document.createElement('canvas');reviewCanvas.width=440;reviewCanvas.height=164;}if(packet)reviewEngine.draw(reviewCanvas,packet.samples,0);}
  function stepReview(delta){if(!reviewPacket)return;reviewPlaying=false;reviewIndex=Math.max(0,Math.min(reviewPacket.samples.length-1,reviewIndex+delta));reviewEngine.draw(reviewCanvas,reviewPacket.samples,reviewIndex);}
  function tickReview(time){if(!reviewPlaying||!reviewPacket)return;const rows=reviewPacket.samples,target=reviewBase+time-reviewStart;let i=reviewIndex;while(i+1<rows.length&&rows[i+1].t_ms<=target)i++;if(i!==reviewIndex){reviewIndex=i;reviewEngine.draw(reviewCanvas,rows,i);}if(i===rows.length-1)reviewPlaying=false;}

  let readingMode=false,monitorFocus=false,visualEvidence={},visualLast=-Infinity,contextActions=0;
  let compositionEvidence=null,compositionCount=0;
  const upgrade=global.PulmoXRIntegratedUpgrade;
  const mrQuality=upgrade.createTrackingQuality(),couplingEvidence=upgrade.createCouplingEvidence();
  let inspectionFilter='all',inspectionVisibilitySaved=null,workspaceMoves=0,workspaceRelayout=false,travelMode=false,travelSteps=0,travelBlocked=0,accessoryEvidence={state:'UNAVAILABLE'};
  const handGrasped=[false,false],travelGates=[global.PulmoXRRecovery.createTravel(),global.PulmoXRRecovery.createTravel()];
  let panelEdit=null,panelMoves=0,panelTarget='monitor',handPanelMoves=0,handPanelLosses=0,handPanelBlocked=0,reachProfile='standard',environmentEvidence=upgrade.observeEnvironment(null),environmentLast=-Infinity,regionalDisplay=false,regionalOverlay=null,regionalLast=-Infinity,regionalEvidenceFinal=null,contactProxy={state:'UNAVAILABLE'};
  const panelPinned=new Set();
  const regionalEvidence=upgrade.createRegionalEvidence();
  let section=null,sectionAxis='x',sectionFraction=.5,sectionSaved=[],sectionClipWas=false,panelOffset=0,accessoryLast=-Infinity,mrAnchorFault=false;
  const respiratoryMotion=global.PulmoXRRespiratoryMotion.create();
  let motionEnabled=false,motionEvidence=respiratoryMotion.reset(),motionReport=null;
  const ebusProbe=global.PulmoXREBUS.createProbe(),ebusVisual=global.PulmoXREBUS.createVisual(THREE,scene),probeGrip=global.PulmoXREmbodiment.createGrip();
  let radialEnabled=false,radialCoupling='air',radialLast=-Infinity,radialEvidence=null,radialRange=20;
  const registrationObserver=global.PulmoXRRegistration.createObserver();
  let registrationEvidence=registrationObserver.snapshot(),contactEvidence=global.PulmoXRContactInterface.evaluate();
  const procedureMetrics=global.PulmoXRProcedureMetrics.create({sampleHz:20});
  procedureMetrics.reset(SEGS);
  const insertedShaft=deviceLab.createShaft(THREE,mGrp);
  const channel=deviceLab.createChannel();
  const accessory=deviceLab.createAccessory(THREE,scene);
  let opticsEnabled=false,shaftEvidence={state:'UNAVAILABLE'};
  const shaftClutch=global.PulmoXRVideoScope.createClutch();
  let deviceVisible=true,clutchAxis=null,clutchHeld=false;
  scene.add(videoScope.group);
  // Quiet, near-field affordances mark the real virtual clutch regions, not a pointer or a second window.
  const gripHintMaterial=new THREE.MeshBasicMaterial({color:0x9abdc9,transparent:true,opacity:.48,depthWrite:false,toneMapped:false});
  const gripHints=[new THREE.Mesh(new THREE.TorusGeometry(.049,.0015,6,36),gripHintMaterial),new THREE.Mesh(new THREE.TorusGeometry(.043,.0015,6,36),gripHintMaterial)];
  gripHints.forEach((g,i)=>{g.rotation.x=Math.PI/2;g.position.y=i?-.20:0;g.visible=false;videoScope.group.add(g);});
  let mrReticle=null,originalModelVisibility=true,mrMenuPositioned=false;
  const instrument=global.PulmoXRBronchoscopyStation;
  const selectGates=[instrument.triggerGate(),instrument.triggerGate()],uiFocus=[instrument.uiFocusGate(),instrument.uiFocusGate()];
  const originalScopeFov=camScope.fov;
  // External instrument inputs are evidence only, never scope control.
  const physicalBench=global.PulmoXRInstrumentTelemetry?.create?.()||null;
  const physicalCalibration=global.PulmoXRPhysicalCalibration?.create({parseFrame:global.PulmoXRInstrumentTelemetry.parseFrame});
  const physicalControl=physicalCalibration&&global.PulmoXRCalibratedControl?.create({calibration:physicalCalibration});
  let serialInput=null;
  const hapticLab=global.PulmoXRHapticLab,cueEngine=hapticLab.createCue(),sensorObserver=hapticLab.createObserver(global.PulmoXRInstrumentTelemetry.parseFrame),hapticDryRun=hapticLab.createDryRun();
  let hapticEvidence=hapticLab.estimate(),lastAdvanceAt=-Infinity,lastAdvanceBlocked=false,lastShaftAt=-Infinity,lastShaftSample=null,lastShaftKey=null,hapticFinal=null;
  function resetHapticContext(){cueEngine.reset();hapticDryRun.stop('CONTEXT_RESET');hapticEvidence=hapticLab.estimate();lastAdvanceAt=-Infinity;lastAdvanceBlocked=false;lastShaftAt=-Infinity;lastShaftSample=null;lastShaftKey=null;}
  function trackedLeftGrip(frame){const s=Array.from(rBro.xr.getSession()?.inputSources||[]).find(x=>x.handedness==='left'&&!x.hand&&x.gripSpace);return !!(s&&currentControllerPose[controllerSources.indexOf(s)]&&s.gamepad?.buttons?.[1]?.pressed&&frame?.getPose(s.gripSpace,rBro.xr.getReferenceSpace()));}
  function updateHapticLab(frame,time){const now=performance.now();const key=[scope.segId,scope.t,getScopeDiameterMm(),getMmPerSceneUnit()].join('/');if(shaftEvidence!==lastShaftSample){lastShaftSample=shaftEvidence;lastShaftAt=now;lastShaftKey=key;}const unchanged=lastShaftKey===key;const advancing=now-lastAdvanceAt<180;hapticEvidence=hapticLab.estimate({shaft:shaftEvidence,reference:getMeshMode()==='reference',tracking:viewerValid,procedure:mode==='procedure',marginAgeMs:unchanged&&Number.isFinite(lastShaftAt)?0:now-lastShaftAt,advancing,blocked:lastAdvanceBlocked});
   const session=rBro.xr.getSession(),left=Array.from(session?.inputSources||[]).find(x=>x.handedness==='left'&&!x.hand&&x.gripSpace),i=controllerSources.indexOf(left),grip=trackedLeftGrip(frame),allowed=active&&viewerValid&&mode==='procedure'&&xrPresentation==='vr'&&patientMotionAllowed()&&!probeLocked()&&!accessoryDeployed()&&!panelEdit;
   const cue=cueEngine.step({now,evidence:hapticEvidence,activeGrip:grip&&i>=0,allowed});if(cue)haptic(i,cue.intensity,cue.durationMs);
   const measured=sensorObserver.snapshot(now),cal=physicalCalibration?.snapshot(now),connected=serialInput?.status().state==='ACQUIRING';hapticDryRun.step({now,reference:getMeshMode()==='reference',tracking:viewerValid,procedure:mode==='procedure',connected,calibrated:!!calibrationLoaded&&!!physicalControl?.snapshot().armed,fresh:!!measured.motion&&!!cal?.corrected,deadman:grip,eligible:allowed&&ebusProbe.snapshot().mode==='off',evidence:hapticEvidence});
  }

  rBro.xr.enabled=true;
  if(rBro.xr.setFramebufferScaleFactor)rBro.xr.setFramebufferScaleFactor(.90);
  // Meta Quest Browser may expose fixed foveation on its XR base layer.
  // Do not modify resolution every frame or claim proven display FPS.
  function configureComfortRendering(){
    const layer=rBro.xr.getSession()?.renderState?.baseLayer;
    try{
      if(layer&&'fixedFoveation' in layer){
        layer.fixedFoveation=.15;
        return 'fixed-foveation requested 0.15; headset performance unverified';
      }
      if(typeof rBro.xr.setFoveation==='function'){
        rBro.xr.setFoveation(.15);
        return 'renderer foveation requested 0.15; headset performance unverified';
      }
      return 'fixed-foveation unsupported; frame-buffer scale 0.90';
    }catch(error){
      return 'fixed-foveation unavailable; '+String(error?.name||'browser restriction').slice(0,45);
    }
  }

  const safe=(a,b,v)=>Math.max(a,Math.min(b,v));
  const vec=(a)=>new THREE.Vector3(a[0],a[1],a[2]);
  const hands=[null,null],grips=[null,null],grab=[null,null],controllerSide=[null,null];
  // WebXR getController(index) is connection-order, NOT reliably left=0/right=1.
  const controllerSources=[null,null],laserLines=[null,null],laserTips=[null,null];
  const aimTargets=[null,null],squeezeHeld=[false,false],hoverPanels=[null,null];
  const attempts={acceptedRay:0,acceptedNear:0,rejected:0,trigger:0,grip:0,movedFrames:0,menuActions:0,thumbstickFrames:0,panelToggles:0,hapticRequests:0};
  let lastAimTime=0,grabFeedback='AIM AT LUNG / HOLD TRIGGER OR GRIP';
  let summonTween=null;
  const handProxies=[new THREE.Group(),new THREE.Group()],handRayObjects=[new THREE.Group(),new THREE.Group()];
  const handSeen=[false,false],handPinched=[false,false],grabSource=[null,null];
  // Render only actually tracked WebXR joints. No avatar or fabricated poses.
  const embodiment=global.PulmoXREmbodiment.createVisual(THREE,scene);
  let bodyEnabled=true,handProcedure=false,procedureInputPreference='auto',procedureInputChanges=0,handSamples={},handMenuBlocked={left:false,right:false},parkedHandle=null,rightOrigin=null,rightDeflection=null,handHeld=false;
  const rightGrip=global.PulmoXREmbodiment.createGrip(),leftGrip=global.PulmoXREmbodiment.createGrip(),handPrecision=global.PulmoXRHandPrecision,thumbLever=handPrecision.createLever();
  let handSteeringMode='wrist',handleOffset=null,handShaftHeld=false,handFeedMm=0,handGain=1;
  function resetEmbodiedGrip(preservePark=false){gripHints.forEach(g=>g.visible=false);rightGrip.reset();leftGrip.reset();probeGrip.reset();thumbLever.reset();rightOrigin=null;rightDeflection=null;handleOffset=null;handHeld=false;handShaftHeld=false;if(!preservePark)parkedHandle=null;}
  function updateHandVisual(i,source,frame,space){
    const points={},radii={};let orientation=null;
    for(const n of global.PulmoXREmbodiment.names){const joint=source.hand.get(n),p=joint&&frame.getJointPose(joint,space),t=p?.transform;if(t?.position&&[t.position.x,t.position.y,t.position.z].every(Number.isFinite)){points[n]=[t.position.x,t.position.y,t.position.z];if(Number.isFinite(p.radius))radii[n]=p.radius;if(n==='wrist'&&t.orientation)orientation=[t.orientation.x,t.orientation.y,t.orientation.z,t.orientation.w];}}
    if(['left','right'].includes(source.handedness))handSamples[source.handedness]={points,radii,orientation};
  }
  function updateEmbodiedBody(frame){
    const session=rBro.xr.getSession(),space=rBro.xr.getReferenceSpace(),controllers={};
    for(const s of session?.inputSources||[]){if(!s.hand&&s.gripSpace){const p=frame?.getPose(s.gripSpace,space)?.transform?.position;if(p)controllers[s.handedness]=[p.x,p.y,p.z];}}
    embodiment.update({head:head.toArray(),right:right.toArray(),forward:forward.toArray(),floor:room.position.y,showBody:bodyEnabled&&xrPresentation==='vr',showHands:xrPresentation==='vr',samples:handSamples,controllers});
  }
  function instrumentGripRegion(side,point,rightHeld){if(!Array.isArray(point)||point.length!==3||!point.every(Number.isFinite))return false;return side==='right'?Math.hypot(point[0],point[2])<.065&&point[1]>-.11&&point[1]<.10:side==='left'&&rightHeld&&Math.hypot(point[0],point[1]+.20,point[2])<.055;}
  function nearInstrumentIntent(side,state){if(!handProcedure||mode!=='procedure'||xrPresentation!=='vr'||!videoScope.group.visible||!state.ready||!patientMotionAllowed())return false;const point=side==='right'&&handSteeringMode==='lever'?state.palm:state.center;if(!point)return false;videoScope.group.updateWorldMatrix(true,false);return instrumentGripRegion(side,videoScope.group.worldToLocal(new THREE.Vector3(...point)).toArray(),handHeld);}
  function parkVirtualScope(){if(parkedHandle)return;const a=procedureAnchor?.head||head,f=procedureAnchor?.forward||forward,r=procedureAnchor?.right||right;parkedHandle=patientReturn?patientStation.mouthWorld().lerp(a,.46).addScaledVector(r,.12).add(new THREE.Vector3(0,-.09,0)):a.clone().addScaledVector(f,.45).addScaledVector(r,.20).add(new THREE.Vector3(0,-.38,0));videoScope.group.position.copy(parkedHandle);videoScope.group.quaternion.identity();videoScope.group.updateWorldMatrix(true,false);}
  function updateBareHandScope(dt){
    const r=handSamples.right,l=handSamples.left;
    const valid=trialInputValid()&&patientMotionAllowed()&&handProcedure&&mode==='procedure'&&xrPresentation==='vr'&&viewerValid&&getMeshMode()==='reference'&&!physicalControl?.snapshot().armed&&!accessoryDeployed()&&!panelEdit&&deviceVisible;
    if(!valid){resetEmbodiedGrip(true);return false;}
    const points=s=>s?.points||{},ori=r?.orientation,ri=r?.intent,li=l?.intent,oldHeld=handHeld;
    const rp=ri?.palm,lp=li?.center;
    parkVirtualScope();
    const R=points(r),palm=R['middle-finger-phalanx-proximal'],span=R.wrist&&palm?Math.hypot(...R.wrist.map((x,i)=>x-palm[i])):0;
    const fingers=['middle-finger-tip','ring-finger-tip','pinky-finger-tip'].map(k=>R[k]);
    const fingerValid=span>.035&&span<.13&&fingers.every(Boolean);
    const curled=fingerValid&&fingers.filter(v=>Math.hypot(...v.map((x,i)=>x-palm[i]))/span<(handHeld?1.18:.88)).length>=2;
    const rClosed=handSteeringMode==='lever'?curled:Boolean(ri?.pinched);
    const canGrip=Boolean(ri?.valid&&ri.ready&&rp&&ori?.every(Number.isFinite)&&!handMenuBlocked.right&&(handSteeringMode!=='lever'||fingerValid));
    const gripPoint=handSteeringMode==='lever'?rp:ri?.center;
    videoScope.group.updateWorldMatrix(true,false);
    const localGrip=gripPoint?videoScope.group.worldToLocal(new THREE.Vector3(...gripPoint)):null;
    const near=Boolean(localGrip&&instrumentGripRegion('right',localGrip.toArray(),handHeld));
    const rg=rightGrip.step({valid:canGrip,closed:rClosed,near,point:gripPoint,dt});
    handHeld=rg.held;scope.velocity=0;handShaftHeld=false;
    if(handHeld){
     const q=new THREE.Quaternion(...ori).normalize(),g=new THREE.Matrix4().compose(new THREE.Vector3(...gripPoint),q,new THREE.Vector3(1,1,1));
     if(!oldHeld||!handleOffset){handleOffset=g.clone().invert().multiply(videoScope.group.matrixWorld);rightOrigin=q.clone();rightDeflection={h:scope.deflH,v:scope.deflV,roll:scope.roll};thumbLever.reset();leftGrip.reset();}
     const s=new THREE.Vector3();g.multiply(handleOffset).decompose(videoScope.group.position,videoScope.group.quaternion,s);videoScope.group.updateWorldMatrix(true,true);
     const handleQ=videoScope.group.quaternion.clone();
     if(!probeLocked()){
      if(handSteeringMode==='lever'){
       const thumb=ri?.thumb?new THREE.Vector3(...ri.thumb):null,local=thumb?videoScope.group.worldToLocal(thumb.clone()):null;
       const pad=videoScope.leverPad.getWorldPosition(new THREE.Vector3()),near=Boolean(thumb&&thumb.distanceTo(pad)<.025);
       const lever=thumbLever.step({valid:Boolean(local),near,point:local?.toArray(),value:scope.deflV,dt});
       if(lever.target!==null)scope.deflV=instrument.rateLimit(scope.deflV,lever.target,dt);
       if(rightOrigin&&rightDeflection){const e=new THREE.Euler().setFromQuaternion(rightOrigin.clone().invert().multiply(q),'YXZ');scope.roll=instrument.rateLimit(scope.roll,rightDeflection.roll+e.y,dt,2.0);}
      }else if(rightOrigin&&rightDeflection){const e=new THREE.Euler().setFromQuaternion(rightOrigin.clone().invert().multiply(q),'YXZ');scope.deflH=instrument.rateLimit(scope.deflH,safe(-1,1,rightDeflection.h+e.y/.65),dt);scope.deflV=instrument.rateLimit(scope.deflV,safe(-1,1,rightDeflection.v-e.x/.65),dt);}
     }else thumbLever.reset();
     const relative=lp?videoScope.group.worldToLocal(new THREE.Vector3(...lp)).toArray():null;
     const radial=ebusProbe.snapshot().mode==='radial';
     if(radial){leftGrip.reset();driveProbe(lp,Boolean(li?.pinched),Boolean(li?.ready&&!handMenuBlocked.left&&lp),dt,handleQ);}
     const lg=leftGrip.step({valid:Boolean(li?.ready&&lp&&!handMenuBlocked.left&&!radial&&!probeLocked()),closed:Boolean(li?.pinched),near:Boolean(relative&&instrumentGripRegion('left',relative,handHeld)),point:relative,axis:[0,-1,0],dt});
     handShaftHeld=lg.held;
     const length=pathCurves[scope.segId]?.getLength()*getMmPerSceneUnit(),mm=lg.deltaMm*handGain;
     if(lg.held&&Number.isFinite(length)&&length>0){if(mm>0){if(!scope.atBranch){advance(mm/length);handFeedMm+=Math.abs(mm);}}else if(mm<0){retract(-mm/length);handFeedMm+=Math.abs(mm);}}
    }else{leftGrip.reset();probeGrip.reset();thumbLever.reset();rightOrigin=null;rightDeflection=null;handleOffset=null;}
    gripHints[0].visible=Boolean(ri?.ready&&!handHeld);gripHints[1].visible=Boolean(li?.ready&&handHeld&&!handShaftHeld);videoScope.group.visible=deviceVisible;videoScope.update({h:scope.deflH,v:scope.deflV,roll:scope.roll,diameterMm:getScopeDiameterMm(),connected:true});return true;
  }
  // A slender, opt-in reference marker attached to the *actual* right
  // WebXR controller grip. It is not a physical bronchoscope model,
  // calibration, haptic device or anatomical collision body.
  const toolProxyOverlay=new THREE.Group();
  toolProxyOverlay.name='xr17c-6dof-controller-only-reference-marker';
  const markerMaterial=new THREE.MeshBasicMaterial({
    color:0x99d7df,transparent:true,opacity:.67,depthWrite:false});
  const referenceShaft=new THREE.Mesh(new THREE.CylinderGeometry(
    .0035,.0035,.15,12),markerMaterial);
  referenceShaft.rotation.x=Math.PI/2;
  referenceShaft.position.z=-.075;
  toolProxyOverlay.add(referenceShaft);
  const referenceTip=new THREE.Mesh(new THREE.SphereGeometry(.008,12,8),
    new THREE.MeshBasicMaterial({color:0xe5e1cc,depthWrite:false}));
  referenceTip.position.z=-.15;toolProxyOverlay.add(referenceTip);
  toolProxyOverlay.visible=false;scene.add(toolProxyOverlay);
  function updateVideoScope(frame,dt){
    if(procedureTrial.running()&&!trialInputValid()){scope.velocity=0;shaftClutch.reset();clutchHeld=false;clutchAxis=null;resetEmbodiedGrip(true);return;}
    if(updateBareHandScope(dt))return;
    if(mode==='procedure'&&handProcedure){scope.velocity=0;shaftClutch.reset();clutchHeld=false;clutchAxis=null;if(deviceVisible&&viewerValid){parkVirtualScope();videoScope.group.visible=true;}return;}
    const session=rBro.xr.getSession(),space=rBro.xr.getReferenceSpace();
    const rightSource=Array.from(session?.inputSources||[]).find(s=>s.handedness==='right'&&s.gripSpace&&!s.hand);
    const leftSource=Array.from(session?.inputSources||[]).find(s=>s.handedness==='left'&&s.gripSpace&&!s.hand);
    const rp=rightSource&&frame?.getPose(rightSource.gripSpace,space)?.transform;
    const lp=leftSource&&frame?.getPose(leftSource.gripSpace,space)?.transform;
    const valid=mode==='procedure'&&viewerValid&&Boolean(rp)&&currentControllerPose[controllerSources.indexOf(rightSource)]===true;
    videoScope.group.visible=Boolean(mode==='procedure'&&viewerValid&&deviceVisible&&(valid||xrPresentation==='vr'));
    if(valid){parkedHandle=null;
      videoScope.group.position.set(rp.position.x,rp.position.y,rp.position.z);
      videoScope.group.quaternion.set(rp.orientation.x,rp.orientation.y,rp.orientation.z,rp.orientation.w);
      videoScope.update({h:scope.deflH,v:scope.deflV,roll:scope.roll,diameterMm:getScopeDiameterMm(),connected:true});
    }else if(videoScope.group.visible){parkVirtualScope();scope.velocity=0;scopeSteering=null;}
    if(ebusProbe.snapshot().mode==='radial'){
      shaftClutch.reset();clutchAxis=null;clutchHeld=false;scope.velocity=0;
      if(valid&&patientMotionAllowed()&&lp&&currentControllerPose[controllerSources.indexOf(leftSource)]===true&&!physicalControl?.snapshot().armed&&!panelEdit)driveProbe([lp.position.x,lp.position.y,lp.position.z],Boolean(leftSource?.gamepad?.buttons?.[1]?.pressed),true,dt,videoScope.group.quaternion);else probeGrip.reset();return;
    }
    const held=valid&&patientMotionAllowed()&&Boolean(lp)&&currentControllerPose[controllerSources.indexOf(leftSource)]===true&&Boolean(leftSource?.gamepad?.buttons?.[1]?.pressed)&&!physicalControl?.snapshot().armed&&!accessoryDeployed()&&!panelEdit;
    if(!held){shaftClutch.reset();clutchAxis=null;clutchHeld=false;return;}
    const rel=new THREE.Vector3(lp.position.x-rp.position.x,lp.position.y-rp.position.y,lp.position.z-rp.position.z);
    if(!clutchAxis){if(rel.length()<.12){scope.velocity=0;return;}clutchAxis=rel.clone().normalize().toArray();}
    clutchHeld=true;scope.velocity=0;
    const mm=shaftClutch.step({held,tracking:true,position:rel.toArray(),axis:clutchAxis,dt});
    const length=pathCurves[scope.segId]?.getLength()*getMmPerSceneUnit();
    if(Number.isFinite(length)&&length>0){if(mm>0)advance(mm/length);else if(mm<0)retract(-mm/length);}
  }
  function updateToolProxy(){
    const rightIndex=controllerSide.findIndex((v,i)=>
      (v==='right'||controllerSources[i]?.handedness==='right')&&
      Boolean(controllerSources[i]?.gripSpace));
    const valid=toolProxy.observe({
      rightGripTracked:rightIndex>=0,procedure:mode==='procedure',
      immersiveVR:xrPresentation==='vr'
    });
    if(valid&&rightIndex>=0){
      const target=grips[rightIndex];
      if(toolProxyOverlay.parent!==target)target.add(toolProxyOverlay);
    }
    toolProxyOverlay.visible=valid;
  }
  const contactMarkers=[];
  let mode='anatomy',active=false,placed=false,viewerValid=false,lastFrame=0;
  let scaleMode='comfort',lastPanelUpdate=0,physicsSnapshot=null;
  let physicsError=null;
  let saved=null,scopeSteering=null,endedXRGeometry=null;
  let gesture=null,worldMenu=null,scopeScreen=null,scopeTexture=null,scopeCanvas=null;
  let button=null,lastFeed=0,actionHitbox=[],summonGeneration=0;
  let menuPage='primary',qualityStatus='unassessed',hostedDestination=null;
  let guidePlane=null,guideTex=null,guideCtx=null,guideHitboxes=[];
  let guideVisible=true,guideStep=0,guideLastState=null,guideActions=0;
  let xrPresentation='vr',backgroundBeforeXR=null,fogBeforeXR=null;
  // Physical acceptance prioritizes a reliable monitor; native layers remain
  // opt-in for a separate measured compositor session.
  const nativeLayersOptIn=false;
  let clearBeforeXR=null,clearAlphaBeforeXR=1,arButton=null,mrHidden=[];
  const tempMatrix=new THREE.Matrix4(),ray=new THREE.Raycaster();
  const modelBox=new THREE.Box3(),head=new THREE.Vector3(),forward=new THREE.Vector3(),right=new THREE.Vector3();
  const tmp=new THREE.Vector3(),tmp2=new THREE.Vector3(),tempBox=new THREE.Box3();
  let boundsCache=null,limitsApplied=0,scaleClamps=0,workspaceClamps=0;
  const viewHistory=global.PulmoXRViewHistory.create(24);
  let pivotMode='center',axisMode='yaw',analogChangedAt=0;
  const handManip=global.PulmoXRHandManipulation,graspGates=[handManip.createGraspGate(),handManip.createGraspGate()],handAnchors=[null,null];
  let handTransformMode='free',handAxis='free',grabRebase=false,handPairRebase=false,handPairFrames=0,handPairPauses=0,handDirectGrasps=0;
  let orientationLocked=false,orientationAnchor=null,ctSpatial=null,ctAxis='axial';
  const viewPose=()=>({
    position:mGrp.position.toArray(),quaternion:mGrp.quaternion.toArray(),
    scale:mGrp.scale.x
  });
  function beginViewChange(){
    if(!active||!placed||mode!=='anatomy')return false;
    return viewHistory.begin(viewPose());
  }
  function finishViewChange(){analogChangedAt=0;return viewHistory.finish(viewPose())}
  function stepViewHistory(direction){
    if(benchAligned)return false;
    if(patientReturn)return false;
    if(mode!=='anatomy'||grab.some(Boolean))return false;
    finishViewChange();
    const pose=direction==='undo'?viewHistory.undo(viewPose()):viewHistory.redo(viewPose());
    if(!pose)return false;
    mGrp.position.fromArray(pose.position);
    mGrp.quaternion.fromArray(pose.quaternion);
    if(orientationLocked)orientationAnchor=mGrp.quaternion.clone();
    mGrp.scale.setScalar(pose.scale);
    constrainSizeAndFocus();grabFeedback=direction.toUpperCase()+' / ANATOMY VIEW RESTORED';
    paint();return true;
  }
  const modelExtent=()=>Math.max(.0001,boundsCache?.size?.x||0,
    boundsCache?.size?.y||0,boundsCache?.size?.z||0);
  const focusWorld=()=>boundsCache?.center
    ?boundsCache.center.clone().multiplyScalar(mGrp.scale.x)
      .applyQuaternion(mGrp.quaternion).add(mGrp.position)
    :mGrp.position.clone();
  function constrainSizeAndFocus(){
    if(!boundsCache)return;
    const desiredScale=mGrp.scale.x;
    const actual=limits.clampScale(Math.max(.0001,desiredScale),modelExtent());
    if(Math.abs(actual-desiredScale)>1e-6){
      const center=focusWorld();
      mGrp.scale.setScalar(actual);
      mGrp.position.copy(center).sub(boundsCache.center.clone()
        .multiplyScalar(actual).applyQuaternion(mGrp.quaternion));
      scaleClamps++;limitsApplied++;
    }
    const focus=focusWorld();
    const range=limits.clampFocus(focus.toArray(),head.toArray());
    if(range.clamped){
      mGrp.position.add(new THREE.Vector3(...range.center).sub(focus));
      workspaceClamps++;limitsApplied++;
    }
    mGrp.updateMatrixWorld(true);
  }
  function haptic(i,intensity=.24,duration=35){
    // Capability-gated, subtle Quest feedback only. Absent actuators must
    // never block select, menu actions or movement, and do not imply real
    // anatomy/tool tissue forces.
    const gp=controllerSources[i]?.gamepad;
    try{
      const actuator=gp?.hapticActuators?.[0];
      const vibration=gp?.vibrationActuator;
      let result=null;
      if(actuator?.pulse)result=actuator.pulse(intensity,duration);
      else if(vibration?.playEffect)result=vibration.playEffect('dual-rumble',{
        duration,strongMagnitude:intensity,weakMagnitude:intensity*.6
      });
      else return;
      attempts.hapticRequests++;
      if(result?.catch)result.catch(()=>{});
    }catch{/* Unsupported Quest/browser haptics: no impact on controls. */}
  }
  function feedbackToController(i){
    if(Number.isInteger(i)&&i>=0&&i<2)haptic(i);
  }
  // Inspection transforms are display-only and are always restored before procedures.
  const referenceLobes=(ctx.getReferenceLobes?.()||[]).map(l=>({...l,home:l.mesh.position.clone(),homeQuat:l.mesh.quaternion.clone()}));
  let lobes=referenceLobes;
  function sourceInspectionParts(){
    const study=getCTStudy?.(),root=ctx.patientData?.gltf;
    const names=study?.manifest?.combined_structure_names;
    if(!study?.meshVerified||!root||!Array.isArray(names)||!names.length||new Set(names).size!==names.length)return [];
    root.updateWorldMatrix(true,true);
    const center=new THREE.Box3().setFromObject(root).getCenter(new THREE.Vector3());
    const extent=new THREE.Box3().setFromObject(root).getSize(new THREE.Vector3()).length();
    const parts=[];root.traverse(mesh=>{
      if(!mesh.isMesh||!names.includes(mesh.name)||!mesh.geometry||!mesh.parent)return;
      mesh.geometry.computeBoundingBox();const box=mesh.geometry.boundingBox;
      if(!box||box.isEmpty())return;
      const mid=mesh.localToWorld(box.getCenter(new THREE.Vector3()));
      const direction=mid.clone().sub(center);
      if(direction.length()<extent*.03){
        const fallback={airway_lumen:[0,0,1],pulmonary_artery:[1,0,0],pulmonary_vein:[-1,0,0]}[mesh.name]||[0,1,0];
        direction.set(...fallback).transformDirection(root.matrixWorld);
      }
      direction.normalize().multiplyScalar(extent*.22);
      const offset=mesh.parent.worldToLocal(mid.clone().add(direction)).sub(mesh.parent.worldToLocal(mid.clone()));
      parts.push({id:mesh.name,name:mesh.name,mesh,offset:offset.toArray(),home:mesh.position.clone(),homeQuat:mesh.quaternion.clone(),source:true});
    });
    return parts.length===names.length&&new Set(parts.map(p=>p.id)).size===names.length?parts:[];
  }
  let inspectMode=false,spread=false,selectedLobe=null,inspectionUnit='lobe';
  const lobeGrabs=[null,null];
  const exam=global.PulmoXRHandExamination,examCapture=exam.createCapture();let caliperArmed=false,caliperPoints=[],caliperCount=0,sectionMoves=0,deckMoves=0,examFinal=null,examPaintAt=-Infinity;
  const examVisual=new THREE.Group();examVisual.name='hmi07-examination-visuals';examVisual.visible=false;scene.add(examVisual);
  const examMat=new THREE.MeshBasicMaterial({color:0xb1d1e5,depthTest:true,toneMapped:false});
  const sectionHandle=new THREE.Mesh(new THREE.SphereGeometry(.023,12,8),examMat);sectionHandle.visible=false;examVisual.add(sectionHandle);
  const caliperTips=[0,1].map(()=>{const o=new THREE.Mesh(new THREE.SphereGeometry(.009,12,8),examMat);o.visible=false;examVisual.add(o);return o;});
  const caliperLine=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]),new THREE.LineBasicMaterial({color:0xb1d1e5,depthTest:true}));caliperLine.frustumCulled=false;caliperLine.visible=false;examVisual.add(caliperLine);
  function clearCaliper(){caliperArmed=false;caliperPoints=[];caliperTips.forEach(o=>o.visible=false);caliperLine.visible=false;}
  function caliperDistance(){if(caliperPoints.length!==2)return null;const audit=getPatientAudit?.();const factor=getMeshMode()==='patient'&&audit?.status==='coframed'&&audit.sourceScaleEligible===true&&Number.isFinite(audit.sceneUnitMetres)&&audit.sceneUnitMetres>0?audit.sceneUnitMetres*1000:null;return exam.distance(caliperPoints[0].model,caliperPoints[1].model,factor);}
  function examSnapshot(){const d=caliperDistance();return {caliperMeasurements:caliperCount,lastDistance:d,sectionMoves,deckMoves,capture:examCapture.snapshot(),physicalAccuracyVerified:false,landmarkCoordinatesIncluded:false};}
  let opticalIndex=0;
  const opticalModes=[{name:'BALANCED',gain:1.25,glare:1},{name:'LOW GLARE',gain:1.12,glare:.25},{name:'DEEP VIEW',gain:1.6,glare:.45}];
  function restoreInspectionVisibility(){if(inspectionVisibilitySaved){for(const [o,v] of inspectionVisibilitySaved)o.visible=v;inspectionVisibilitySaved=null;}inspectionFilter='all';}
  function filterLobes(){
    if(!inspectMode||!selectedLobe)return false;
    release(0);release(1);clearSection();const isolate=inspectionFilter!=='isolate';restoreInspectionVisibility();
    if(isolate){inspectionVisibilitySaved=lobes.map(l=>[l.mesh,l.mesh.visible]);const vis=upgrade.inspectionVisibility(lobes.map(l=>l.id),selectedLobe,'isolate');lobes.forEach((l,i)=>l.mesh.visible=inspectionVisibilitySaved[i][1]&&vis[i]);inspectionFilter='isolate';}
    return true;
  }
  function clearSection(){if(!section)return;examCapture.end();sectionHandle.visible=false;for(const row of sectionSaved){row.mesh.material=row.material;for(const material of row.clones)material.dispose();}sectionSaved=[];rBro.localClippingEnabled=sectionClipWas;section=null;}
  function updateSection(){if(!section)return;const l=lobes.find(l=>l.id===selectedLobe);if(!l){clearSection();return;}const mesh=l.mesh;mesh.updateWorldMatrix(true,false);const bounds=section.bounds;const axis=sectionAxis;const point=bounds.getCenter(new THREE.Vector3());point[axis]=bounds.min[axis]+(bounds.max[axis]-bounds.min[axis])*sectionFraction;const normal=new THREE.Vector3();normal[axis]=1;section.plane.setFromNormalAndCoplanarPoint(normal,point).applyMatrix4(mesh.matrixWorld);const handle=point.clone(),edge=axis==='x'?'y':'x';handle[edge]=bounds.max[edge];sectionHandle.position.copy(mesh.localToWorld(handle));sectionHandle.visible=active&&placed&&mode==='anatomy'&&xrPresentation==='vr'&&mesh.visible;}
  function toggleSection(){if(section){clearSection();return;}if(!inspectMode||!selectedLobe)return;const l=lobes.find(l=>l.id===selectedLobe);if(!l?.mesh?.geometry)return;const mesh=l.mesh;mesh.geometry.computeBoundingBox();const bounds=mesh.geometry.boundingBox?.clone();if(!bounds||bounds.isEmpty())return;release(0);release(1);sectionClipWas=rBro.localClippingEnabled;rBro.localClippingEnabled=true;section={plane:new THREE.Plane(),bounds};const material=mesh.material;const clones=(Array.isArray(material)?material:[material]).map(a=>{const b=a.clone();b.clippingPlanes=[...(a.clippingPlanes||[]),section.plane];b.needsUpdate=true;return b;});mesh.material=Array.isArray(material)?clones:clones[0];sectionSaved.push({mesh,material,clones});updateSection();}
  function resetLobes(){
    clearSection();restoreInspectionVisibility();clearCaliper();lobeGrabs.fill(null);selectedLobe=null;spread=false;
    for(const l of lobes){l.mesh.position.copy(l.home);l.mesh.quaternion.copy(l.homeQuat);l.mesh.updateMatrixWorld(true);}
  }
  function setInspection(enabled){
    if(enabled&&benchAligned)return false;
    if(enabled&&mode!=='anatomy')return false;
    release(0);release(1);resetLobes();
    if(enabled){
      lobes=getMeshMode()==='reference'?referenceLobes:sourceInspectionParts();
      if(!lobes.length){inspectMode=false;grabFeedback='NO VERIFIED SEPARABLE SOURCE STRUCTURES';return false;}
      if(lobes.some(l=>l.source)&&ctSpatial?.snapshot().visible){ctSpatial.setVisible(false);}
      inspectionUnit='lobe';
    }
    inspectMode=enabled;
    if(!enabled)lobes=referenceLobes;
    grabFeedback=enabled?'STRUCTURE INSPECTION / AIM AND HOLD GRIP OR PINCH':'ASSEMBLED LUNG / WHOLE ORGAN GRAB';
    return true;
  }
  function spreadLobes(unit='lobe'){
    if(!inspectMode&&!setInspection(true))return;
    release(0);release(1);resetLobes();spread=true;if(lobes.some(l=>l.source))unit='lobe';inspectionUnit=unit;
    for(const l of lobes){const offset=unit==='lung'?[l.id.startsWith('R')?.65:-.65,0,0]:l.offset;l.mesh.position.add(new THREE.Vector3(...offset));l.mesh.updateMatrixWorld(true);}
    grabFeedback=unit==='lung'?'SEPARATED LUNGS / GRAB EITHER SIDE':'EXPLODED VIEW / GRAB INDIVIDUAL STRUCTURES';
  }
  const surfaceTarget=()=> (inspectMode?lobes.map(l=>l.mesh):getAnatomyMeshes()).filter(o=>o&&o.visible&&o.isObject3D);
  const trackedController=i=>currentControllerPose[i]?(controllerSources[i]?.gripSpace?grips[i]:hands[i]):null;
  const effectiveGrip=i=>grabSource[i]==='hand'?handProxies[i]:trackedController(i);
  const release=(i,source=null,input=null)=>{
    if(panelEdit?.i===i&&(!source||source===(panelEdit.source||'controller'))&&(!input||input==='grip'))stopPanelEdit();
    if(source&&grabSource[i]&&grabSource[i]!==source)return;
    if(input&&grab[i]&&grab[i].input!==input)return;
    const endedGrab=grab[i];
    lobeGrabs[i]=null;handAnchors[i]=null;
    grab[i]=null;grabSource[i]=null;
    if(endedGrab&&!grab.some(Boolean))finishViewChange();
    if(endedGrab){
      // Release is deterministic: the model stays where it was placed.
      // No automatic summon, resize, teleport or camera movement on tap.
      grabFeedback='RELEASED '+(endedGrab.method||'ANATOMY')+' / POSITION PRESERVED';
      if(source==='controller')haptic(i,.10,22);
    }
    if(scopeSteering?.i===i&&(!source||source==='controller'))scopeSteering=null;
    if(grab[0]&&!grab[1]){if(endedGrab?.input==='grasp'||source==='hand'||grabSource[0]==='hand')grabRebase=true;else capture(0);}
    if(grab[1]&&!grab[0]){if(endedGrab?.input==='grasp'||source==='hand'||grabSource[1]==='hand')grabRebase=true;else capture(1);}
    gesture=null;handPairRebase=false;
  };
  // Actual source centerlines and scope position, independent of the optical feed.
  const routeOverlay=new THREE.Group();routeOverlay.name='xr21-source-airway-location';routeOverlay.visible=false;mGrp.add(routeOverlay);
  let routeVisible=true,routeSegment=null;
  const routeLines=new Map();
  for(const seg of SEGS){
    const curve=pathCurves[seg.id];if(!curve)continue;
    const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(24)),
      new THREE.LineBasicMaterial({color:0x7294a4,transparent:true,opacity:.42,depthTest:false,depthWrite:false}));
    line.renderOrder=32;routeOverlay.add(line);routeLines.set(seg.id,line);
  }
  const routeTip=new THREE.Mesh(new THREE.SphereGeometry(.038,12,8),
    new THREE.MeshBasicMaterial({color:0xe9d7a3,depthTest:false,depthWrite:false}));
  routeTip.renderOrder=33;routeOverlay.add(routeTip);
  function updateRouteOverlay(){
    routeOverlay.visible=mode==='procedure'&&routeVisible&&getMeshMode()==='reference';
    if(!routeOverlay.visible)return;
    if(routeSegment!==scope.segId){
      routeSegment=scope.segId;
      const route=global.PulmoXRProcedureGuide.route({segments:SEG_MAP,segmentId:scope.segId});
      for(const [id,line] of routeLines){line.material.color.setHex(id===scope.segId?0x9ce8d9:route.ids?.includes(id)?0x83b9c3:0x7294a4);line.material.opacity=id===scope.segId?1:route.ids?.includes(id)?.8:.35;}
    }
    const curve=pathCurves[scope.segId];if(curve)routeTip.position.copy(curve.getPoint(Math.max(0,Math.min(1,scope.t))));
  }
  function setMode(next){
    if(alignment.running()||benchmark.running())return false;
    if(procedureTrial.running()&&next!==mode){stopProcedureTrial('mode-exit');}
    if(patientData.hostedRodControls&&next!=='anatomy')return false;
    if(next==='procedure'&&campusActive&&!global.PulmoReferenceCampus.procedureAllowed(campus.G,campusLocal())){grabFeedback='ENTER INTERVENTIONAL SCIENCES FIRST';paint();return false;}
    if(next==='procedure'&&benchAligned){grabFeedback='RELEASE BENCH ALIGNMENT BEFORE PROCEDURE';paint();return false;}
    if(!['anatomy','procedure'].includes(next))return false;
    // A4: the actual original bronchoscope traverses SEGS (a reference
    // tree), not the uploaded CT GLB. Never silently call that patient-specific.
    if(next==='procedure'&&xrPresentation==='ar'&&!placed){
      grabFeedback='PLACE REFERENCE ANATOMY BEFORE ENTERING BRONCHOSCOPY';
      paint();return false;
    }
    if(next==='procedure'&&getMeshMode()!=='reference'){
      grabFeedback='CT-SPECIFIC BRONCHOSCOPY BLOCKED / NO REGISTERED AIRWAY';
      showToast('The CT mesh has no reviewed airway centreline. Return to the procedural reference before bronchoscopy.','warn');
      paint();return false;
    }
    if(mode==='anatomy'&&next!=='anatomy'){finishViewChange();if(inspectMode)setInspection(false);}
    summonGeneration++;
    const previousMode=mode;if(next!==previousMode){liveVideo.reset();monitorStatus='not-started';monitorImage.visible=false;}if(next!==previousMode){travelMode=false;resetTravelGates();resetControllerRecovery();handNeutral.fill(false);resetHandIntent();scope.velocity=0;}if(next!=='procedure')leavePatientStation();resetEmbodiedGrip();
    stopPanelEdit();panelPinned.clear();mode=next;grab[0]=grab[1]=null;grabSource.fill(null);
    gesture=null;scopeSteering=null;summonTween=null;
    grabFeedback='AIM AT LUNG / HOLD TRIGGER OR GRIP';
    if(next!=='procedure'){if(localRecording.snapshot().running){stopRecording('PROCEDURE_EXIT');const packet=localRecording.packet();if(packet)loadRecordedReview(packet);}lastShaftAt=-Infinity;lastShaftSample=shaftEvidence;lastShaftKey=null;hapticDryRun.stop('PROCEDURE_EXIT');hapticEvidence=hapticLab.estimate();lastAdvanceAt=-Infinity;ebusProbe.reset();probeGrip.reset();ebusVisual.hide();radialEnabled=false;radialEvidence=null;ctx.setReferenceMotion?.(1);motionEvidence=respiratoryMotion.snapshot(false);procedureMetrics.suspend();videoScope.group.visible=false;shaftClutch.reset();clutchAxis=null;clutchHeld=false;insertedShaft.hide();channel.reset();accessory.group.visible=false;}
    if(previousMode!==next){clinicalBranchSetup=false;monitorFocus=false;menuPage=next==='procedure'?'station':xrPresentation==='ar'&&!placed?'mr':'primary';actionHitbox=panelLayouts[menuPage];hoverPanels.fill(null);}
    if(scopeScreen)scopeScreen.visible=next==='procedure';
    if(next!=='procedure'){ebusScreen.visible=false;endoscopyTower.hide();ultrasoundTower.hide();}
    if(guidePlane)guidePlane.visible=next==='procedure'&&guideVisible&&xrPresentation!=='vr';
    if(next==='anatomy'){scope.velocity=0;if(active&&physicalControl?.snapshot().armed&&previousMode==='procedure')physicalControl.stop('PROCEDURE_EXIT');}
    updateRouteOverlay();
    if(next==='procedure'){
      if(previousMode!==next){procedureAnchor=null;worldMenu.visible=true;compactDock.visible=false;}
      camScope.fov=station.snapshot().fovDegrees;
      camScope.updateProjectionMatrix();
      if(previousMode!==next&&xrPresentation==='vr'&&active&&viewerValid&&!patientReturn){enterPatientStation();refreshProcedureInput();}
      positionPanels();
    }else if(active&&viewerValid)positionPanels();
    paint();return true;
  }
  function headPose(frame){
    const ref=rBro.xr.getReferenceSpace();
    if(!frame||!ref)return false;
    const p=frame.getViewerPose(ref)?.transform;
    if(!p)return false;
    if(![p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w].every(Number.isFinite))return false;
    head.set(p.position.x,p.position.y,p.position.z);
    const q=new THREE.Quaternion(p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w).normalize();
    forward.set(0,0,-1).applyQuaternion(q).setY(0);
    if(forward.lengthSq()<.01)forward.set(0,0,-1);
    forward.normalize();
    right.set(1,0,0).applyQuaternion(q).setY(0);
    if(right.lengthSq()<.01)right.set(1,0,0);
    right.normalize();viewerValid=true;return true;
  }
  function sourceBounds(){
    // Measure the actual original geometry, excluding effects, background,
    // particles, floor, menu or XR controllers.
    modelBox.makeEmpty();
    mGrp.updateMatrixWorld(true);
    const rootInverse=new THREE.Matrix4().copy(mGrp.matrixWorld).invert();
    const local=new THREE.Matrix4();
    const objects=surfaceTarget();
    for(const root of objects){
      root.traverse(obj=>{
        if(!(obj.isMesh||obj.isPoints)||!obj.geometry)return;
        if(!obj.geometry.boundingBox)obj.geometry.computeBoundingBox();
        if(!obj.geometry.boundingBox)return;
        obj.updateMatrixWorld(true);
        local.multiplyMatrices(rootInverse,obj.matrixWorld);
        modelBox.union(obj.geometry.boundingBox.clone().applyMatrix4(local));
      });
    }
    if(modelBox.isEmpty())return {center:new THREE.Vector3(),size:new THREE.Vector3(2,2,1)};
    return {center:modelBox.getCenter(new THREE.Vector3()),size:modelBox.getSize(new THREE.Vector3())};
  }
  // Reachable seated default: the anatomy is close enough for a real grip,
  // while remote laser grabs still work at larger distances.
  function placeOnMRSurface(point){
    if(xrPresentation!=='ar'||!viewerValid)return false;
    if(!point||![point.x,point.y,point.z].every(Number.isFinite))return false;
    const target=new THREE.Vector3(point.x,point.y,point.z);
    const reach=head.distanceTo(target);
    if(reach<.25||reach>2.8){
      grabFeedback='SURFACE OUTSIDE WORK AREA / REPOSITION';
      mrPlacement.reposition();paint();return false;
    }
    release(0);release(1);summonGeneration++;summonTween=null;
    const bounds=sourceBounds();boundsCache=bounds;
    const scale=limits.clampScale(
      Math.min(.68/Math.max(.0001,bounds.size.x),
        .64/Math.max(.0001,bounds.size.y)),modelExtent());
    mGrp.quaternion.identity();mGrp.scale.setScalar(scale);
    // Upright, bounded reference anatomy stands above a real hit surface.
    // Do not rotate the lung by the XR plane normal or infer clinical scale.
    const center=target.clone().add(new THREE.Vector3(0,
      Math.max(.05,bounds.size.y*scale*.5+.025),0));
    mGrp.position.copy(center).sub(bounds.center.clone().multiplyScalar(scale));
    mGrp.visible=true;mGrp.updateWorldMatrix(true,false);
    placed=true;scaleMode='mr-surface-comfort';
    grabFeedback='MR SURFACE CONFIRMED / '+mrPlacement.snapshot().anchorStatus.toUpperCase();
    positionPanels();paint();return true;
  }
  function frameGroup(distance=.76,width=.52){
    if(alignment.running()||benchmark.running()||procedureTrial.running())return false;
    if(mode==='procedure'){positionPanels(true);return true;}
    if(benchAligned){positionPanels();return true;}
    if(!viewerValid)return false;if(patientReturn){positionPanels();return true;}stopPanelEdit();panelPinned.clear();
    if(placed){finishViewChange();beginViewChange();}
    summonGeneration++;summonTween=null;
    release(0);release(1);
    if(placed){finishViewChange();beginViewChange();}
    const bounds=sourceBounds();boundsCache=bounds;
    const scale=limits.clampScale(Math.min(width/Math.max(.0001,bounds.size.x),
      .65/Math.max(.0001,bounds.size.y)),modelExtent());
    const center=head.clone().addScaledVector(forward,distance).add(new THREE.Vector3(0,-.20,0));
    mGrp.quaternion.identity();
    if(orientationLocked)orientationAnchor=mGrp.quaternion.clone();
    mGrp.scale.setScalar(scale);scaleMode='comfort';
    mGrp.position.copy(center).sub(bounds.center.clone().multiplyScalar(scale));
    mGrp.updateMatrixWorld(true);placed=true;
    constrainSizeAndFocus();positionPanels();
    finishViewChange();return true;
  }
  function setSourceScale(){
    const audit=getPatientAudit?.();
    if(!audit||getMeshMode()!=='patient'||audit.status!=='coframed'||
       !audit.sourceScaleEligible||mode!=='anatomy'||grab.some(Boolean))
      return false;
    const sourceScale=audit.sceneUnitMetres;
    if(!Number.isFinite(sourceScale)||sourceScale<.005||sourceScale>2)return false;
    const bounds=sourceBounds();boundsCache=bounds;
    // A deliberate source-scale request must not produce a room-filling organ.
    const visibleWidth=sourceScale*modelExtent();
    if(visibleWidth>limits.CONFIG.maximumSpanM||visibleWidth<limits.CONFIG.minimumSpanM){
      showToast('Physical source scale outside comfortable view; retaining bounded size','warn');
      return false;
    }
    beginViewChange();
    const local=bounds.center;
    const currentCenter=local.clone().multiplyScalar(mGrp.scale.x)
      .applyQuaternion(mGrp.quaternion).add(mGrp.position);
    mGrp.scale.setScalar(sourceScale);
    mGrp.position.copy(currentCenter)
      .sub(local.clone().multiplyScalar(sourceScale).applyQuaternion(mGrp.quaternion));
    scaleMode='source-derived';
    constrainSizeAndFocus();finishViewChange();
    return true;
  }
  function clearanceState(){
    const seg=SEG_MAP[scope.segId];
    if(!seg||!global.PulmoXR08)return null;
    try{
      return global.PulmoXR08.assessLumenClearance({
        segment:seg,t:scope.t,scopeDiameterMm:getScopeDiameterMm(),
        mmPerSceneUnit:getMmPerSceneUnit()
      });
    }catch{return null}
  }
  function workspaceCanMove(){return !benchAligned&&!spatialCal.snapshot().armed&&active&&viewerValid&&placed&&xrPresentation==='vr'&&mode==='anatomy'&&!grab.some(Boolean)&&!handGrasped.some(Boolean)&&!workspaceRelayout&&!panelEdit&&!examCapture.current()&&!benchmark.running()&&!alignment.running()&&!physicalControl?.snapshot().armed&&!summonTween;}
  function resetTravelGates(){travelGates.forEach(g=>g.reset());}
  function toggleTravel(){
    if(alignment.running()||benchmark.running())return false;
    if(travelMode){travelMode=false;resetTravelGates();resetControllerRecovery();handNeutral.fill(false);grabFeedback='ANATOMY CONTROLS / STICKS TRANSFORM ORGAN';paint();return true;}
    if(!workspaceCanMove()){grabFeedback='TRAVEL REQUIRES FREE VR ANATOMY WORKSPACE';paint();return false;}
    finishViewChange();travelMode=true;resetTravelGates();resetControllerRecovery();handNeutral.fill(false);grabFeedback='TRAVEL / LEFT STICK STEP · RIGHT STICK TURN';paint();return true;
  }
  function moveWorkspace(command){
    if(!workspaceCanMove())return false;
    const ref=rBro.xr.getReferenceSpace(),Ctor=global.XRRigidTransform;
    if(!Ctor||!ref?.getOffsetReferenceSpace||!rBro.xr.setReferenceSpace)return false;
    if(campusActive){const spec=global.PulmoReferenceCampus.motion(campus.G,campusLocal(),forward.toArray(),right.toArray(),command);if(!spec||!campusOffset(spec.target,spec.yaw)){grabFeedback='CAMPUS VIRTUAL BOUNDARY / MOVEMENT BLOCKED';return false;}workspaceMoves++;return true;}
    const start=head.toArray(),origin=room.position.toArray(),obstacles=[{center:plinth.getWorldPosition(new THREE.Vector3()).toArray(),radius:.78}];
    let spec;if(command==='viewpoint'){const target=[origin[0],start[1],origin[2]+1.6];spec=upgrade.targetOffset({head:start,target,room:origin,obstacles});}else{spec=upgrade.workspaceTransform({head:start,forward:forward.toArray(),right:right.toArray(),room:origin,command});if(spec&&!spec.yaw&&!upgrade.clearWorkspacePath(start,start.map((v,i)=>v-spec.translation[i]),obstacles))spec=null;}
    if(!spec){grabFeedback='VIRTUAL WORKSPACE BOUNDARY / MOVEMENT BLOCKED';paint();return false;}
    try{const [x,y,z]=spec.translation;rBro.xr.setReferenceSpace(ref.getOffsetReferenceSpace(new Ctor({x,y,z},{x:0,y:Math.sin(spec.yaw/2),z:0,w:Math.cos(spec.yaw/2)})));workspaceMoves++;workspaceRelayout=true;return true;}
    catch(error){grabFeedback='WORKSPACE OFFSET UNAVAILABLE';paint();return false;}
  }
  function selectedPanel(){return panelTarget==='ebus'?ebusScreen:panelTarget==='guide'?guidePlane:panelTarget==='menu'?worldMenu:scopeScreen;}
  function stopPanelEdit(reason='release'){if(panelEdit){const edit=panelEdit;panelPinned.add(edit.object);panelEdit=null;panelMoves++;if(edit.source==='hand'){if(reason==='tracking-loss')handPanelLosses++;if(edit.moved)handPanelMoves++;grabFeedback=reason==='tracking-loss'?'HAND TRACKING LOST / WINDOW POSITION PRESERVED':'WINDOW RELEASED / POSITION PRESERVED';}}}
  function startPanelEdit(i,object){if(mode==='procedure')return false;if(!object?.visible||panelEdit||!viewerValid||grab.some(Boolean)||handGrasped.some(Boolean)||summonTween||workspaceRelayout||examCapture.current())return false;const grip=trackedController(i);if(!grip)return false;grip.updateWorldMatrix(true,false);object.updateWorldMatrix(true,false);panelEdit={i,object,source:'controller',relative:new THREE.Matrix4().copy(grip.matrixWorld).invert().multiply(object.matrixWorld)};return true;}
  function updatePanelEdit(dt){if(!panelEdit||panelEdit.source==='hand')return;const {i,object,relative}=panelEdit;const grip=trackedController(i);if(!grip||!controllerSources[i]||!viewerValid){stopPanelEdit();return;}grip.updateWorldMatrix(true,false);const p=new THREE.Vector3(),q=new THREE.Quaternion(),s=new THREE.Vector3();new THREE.Matrix4().multiplyMatrices(grip.matrixWorld,relative).decompose(p,q,s);const bounded=upgrade.boundedPanelPosition(head.toArray(),p.toArray());if(!bounded)return;const step=upgrade.limitedStep(object.position.toArray(),bounded,dt,1.8);if(step){const p=new THREE.Vector3(...step);if(object===worldMenu&&!handPanelClear(object,p))return;object.position.copy(p);}object.lookAt(head);object.updateWorldMatrix(true,false);}
  // HMI09: explicit near-header pinch clutch, exclusive to the anatomy console.
  const reachProfiles={standard:{depth:.91,side:.72,y:-.02,scale:1,railDepth:.98,railSide:.46,railY:-.43},near:{depth:.64,side:.49,y:-.14,scale:.82,railDepth:.60,railSide:.30,railY:-.30},seated:{depth:.70,side:.50,y:-.30,scale:.86,railDepth:.64,railSide:.30,railY:-.36}};
  function handHeaderCandidate(x,y,z){return [x,y,z].every(Number.isFinite)&&x>=-.40&&x<=.04&&y>=.155&&y<=.24&&z>=-.018&&z<=.075;}
  function handPanelClear(object,point){const d=point.clone().sub(head);const R=forward.clone().cross(new THREE.Vector3(0,1,0)).normalize();const e=spatialExperience.panelEnvelope({right:d.dot(R),y:d.y,depth:d.dot(forward),scale:object.scale.x},.82,.48);if(!e)return false;if(!mGrp.visible)return true;if(!boundsCache)return false;const half=boundsCache.size.clone().multiplyScalar(.5),center=boundsCache.center;const pts=[];mGrp.updateWorldMatrix(true,false);for(const x of [-half.x,half.x])for(const y of [-half.y,half.y])for(const z of [-half.z,half.z]){const p=center.clone().add(new THREE.Vector3(x,y,z)).applyMatrix4(mGrp.matrixWorld).sub(head);pts.push([p.dot(R),p.y,p.dot(forward)]);}const anatomy=spatialExperience.envelope(pts);return Boolean(anatomy&&spatialExperience.overlap(e,anatomy)<1e-8);}
  function stepHandPanel(i,state,point,occupied,now){const edit=panelEdit;if(edit?.source==='controller')return true;const allowed=active&&viewerValid&&placed&&mode==='anatomy'&&xrPresentation==='vr'&&menuPage==='panel-edit'&&worldMenu.visible&&!benchAligned&&!spatialCal.snapshot().armed&&!physicalControl?.snapshot().armed&&!examCapture.current()&&!grab.some(Boolean)&&!handGrasped.some(Boolean)&&!workspaceRelayout&&!summonTween;
    if(edit?.source==='hand'){if(edit.i!==i)return true;if(!allowed||occupied||!state.ready||!state.pinched){stopPanelEdit(!state.ready?'tracking-loss':'release');paint();return true;}const dt=Math.min(.05,Math.max(0,(now-edit.at)/1000));edit.at=now;const desired=edit.start.clone().add(point.clone().sub(edit.anchor));const bounded=upgrade.boundedPanelPosition(head.toArray(),desired.toArray());const next=bounded&&upgrade.limitedStep(edit.object.position.toArray(),bounded,dt,1.0);if(next){const p=new THREE.Vector3(...next);if(handPanelClear(edit.object,p)){edit.object.position.copy(p);edit.object.lookAt(head);edit.object.updateWorldMatrix(true,false);edit.moved=edit.moved||edit.start.distanceTo(p)>.005;}else handPanelBlocked++;}return true;}
    if(edit||!allowed||occupied||!state.ready||!state.started)return false;worldMenu.updateWorldMatrix(true,false);const q=worldMenu.worldToLocal(point.clone());if(!handHeaderCandidate(q.x,q.y,q.z))return false;panelPinned.add(worldMenu);panelEdit={i,object:worldMenu,source:'hand',start:worldMenu.position.clone(),anchor:point.clone(),at:now,moved:false};scope.velocity=0;scopeSteering=null;shaftClutch.reset();grabFeedback='PINCH HELD / MOVE WINDOW / RELEASE TO FIX';paint();return true;
  }
  // HMI10 selection protocol: fixed sequence, actual interaction path, aggregate local evidence only.
  function createSelectionBenchmark(){const sequence=['A','D','B','C','D','A','C','B'];let trial=null,records=[];const modes=['hand-touch','hand-ray','controller-ray'];function start(source,owner,time,condition={}){if(trial||!modes.includes(source)||![0,1].includes(owner)||!Number.isFinite(time))return false;trial={source,owner,start:time,index:0,wrong:0,otherInput:0,interruptions:0,interrupted:false,condition:{reachProfile:typeof condition.reachProfile==='string'?condition.reachProfile:'unspecified',readingMode:typeof condition.readingMode==='boolean'?condition.readingMode:null,consoleDistanceM:Number.isFinite(condition.consoleDistanceM)?condition.consoleDistanceM:null,consoleScale:Number.isFinite(condition.consoleScale)?condition.consoleScale:null}};return true;}function finish(time,reason){if(!trial)return false;const t=trial;records.push({protocol:'HMI10_SELECTION_V1',source:t.source,...t.condition,completed:reason==='complete',reason,correct:t.index,wrongTarget:t.wrong,otherInput:t.otherInput,trackingInterruptions:t.interruptions,elapsedMs:Math.round(Math.max(0,time-t.start)),targetCount:sequence.length});if(records.length>48)records.shift();trial=null;return true;}function select(target,source,owner,time){if(!trial||!Number.isFinite(time)||time<trial.start)return false;if(source!==trial.source||owner!==trial.owner){trial.otherInput++;return false;}if(target!==sequence[trial.index]){trial.wrong++;return false;}trial.index++;if(trial.index===sequence.length)finish(time,'complete');return true;}function observe(valid){if(!trial)return;if(!valid&&!trial.interrupted)trial.interruptions++;trial.interrupted=!valid;}return {start,select,observe,finish,running:()=>!!trial,current:()=>trial?{source:trial.source,owner:trial.owner,target:sequence[trial.index],correct:trial.index,wrong:trial.wrong,otherInput:trial.otherInput,interruptions:trial.interruptions}:null,snapshot:()=>({protocol:'HMI10_SELECTION_V1',targetCount:sequence.length,results:records.map(x=>({...x})),active:!!trial,rawTrajectoryIncluded:false,physicalAccuracyVerified:false}),reset(){trial=null;records=[];}};}
  const benchmark=createSelectionBenchmark();
  // HMI10-B: isolated virtual rigid-body alignment task. No anatomical transforms.
  function alignmentError(p,q,tp,tq){const finite=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);if(!finite(p,3)||!finite(tp,3)||!finite(q,4)||!finite(tq,4))return null;const a=Math.hypot(...q),b=Math.hypot(...tq);if(a<1e-8||b<1e-8)return null;const dot=Math.min(1,Math.max(0,Math.abs(q.reduce((v,x,i)=>v+x*tq[i],0)/(a*b))));return {positionMm:1000*Math.hypot(...p.map((x,i)=>x-tp[i])),orientationDeg:2*Math.acos(dot)*180/Math.PI};}
  function createAlignmentEvidence(){let trial=null,results=[];const modes=['hand','controller'];function start(source,owner,gain,now){if(trial||!modes.includes(source)||![0,1].includes(owner)||![1,.2,.05].includes(gain)||!Number.isFinite(now)||(source==='controller'&&gain!==1))return false;trial={source,owner,gain,start:now,grips:0,interruptions:0,interrupted:false,pathM:0,angularDeg:0};return true;}function observe(valid){if(!trial)return;if(!valid&&!trial.interrupted)trial.interruptions++;trial.interrupted=!valid;}function grip(){if(trial)trial.grips++;}function movement(m,deg){if(trial&&Number.isFinite(m)&&m>=0&&Number.isFinite(deg)&&deg>=0){trial.pathM+=m;trial.angularDeg+=deg;}}function finish(now,reason,error){if(!trial||!Number.isFinite(now)||now<trial.start)return false;const t=trial,e=error&&Number.isFinite(error.positionMm)&&Number.isFinite(error.orientationDeg)?error:null;const round=x=>Math.round(x*100)/100;results.push({protocol:'HMI10_ALIGNMENT_V1',source:t.source,gain:t.gain,completed:reason==='submitted'&&!!e,reason,elapsedMs:Math.round(now-t.start),positionErrorMm:e?round(e.positionMm):null,orientationErrorDeg:e?round(e.orientationDeg):null,engineeringTargetMet:reason==='submitted'&&!!e&&e.positionMm<=5&&e.orientationDeg<=5,gripEngagements:t.grips,trackingInterruptions:t.interruptions,virtualTravelMm:round(t.pathM*1000),virtualAngularTravelDeg:round(t.angularDeg),targetOffsetMm:80,targetYawDeg:20,physicalAccuracyVerified:false});if(results.length>48)results.shift();trial=null;return true;}return {start,observe,grip,movement,finish,current:()=>trial?{...trial}:null,running:()=>!!trial,snapshot:()=>({protocol:'HMI10_ALIGNMENT_V1',results:results.map(r=>({...r})),active:!!trial,rawTrajectoryIncluded:false,physicalAccuracyVerified:false}),reset(){trial=null;results=[];}};}
  const alignment=createAlignmentEvidence(),alignmentGroup=new THREE.Group(),alignmentProp=new THREE.Group(),alignmentTarget=new THREE.Group();alignmentGroup.name='hmi10-isolated-alignment-bench';alignmentGroup.visible=false;scene.add(alignmentGroup);alignmentGroup.add(alignmentProp,alignmentTarget);
  const alignmentMat=new THREE.MeshBasicMaterial({color:0x9bbdd3,toneMapped:false}),alignmentMark=new THREE.MeshBasicMaterial({color:0xd9b78c,toneMapped:false}),alignmentGhost=new THREE.MeshBasicMaterial({color:0x64c4c9,wireframe:true,toneMapped:false,transparent:true,opacity:.65,depthWrite:false});
  for(const [g,mat,mark] of [[alignmentProp,alignmentMat,alignmentMark],[alignmentTarget,alignmentGhost,alignmentGhost]]){const body=new THREE.Mesh(new THREE.BoxGeometry(.075,.035,.045),mat),key=new THREE.Mesh(new THREE.BoxGeometry(.018,.028,.018),mark);key.position.set(.025,.027,.012);g.add(body,key);}
  let alignmentGrip=null,alignmentNeutral=false,alignmentSavedVisibility=null,alignmentSavedOrigin=null,alignmentPaintAt=-Infinity,alignmentGain=1;
  function alignmentErrors(){return alignmentError(alignmentProp.position.toArray(),alignmentProp.quaternion.toArray(),alignmentTarget.position.toArray(),alignmentTarget.quaternion.toArray());}
  function alignmentAllowed(){return active&&viewerValid&&placed&&mode==='anatomy'&&xrPresentation==='vr'&&worldMenu.visible&&menuPage==='hmi-alignment'&&!benchAligned&&!spatialCal.snapshot().armed&&!physicalControl?.snapshot().armed&&!panelEdit&&!examCapture.current()&&!section&&!caliperArmed&&!grab.some(Boolean)&&!handGrasped.some(Boolean)&&!summonTween&&!workspaceRelayout&&!patientData.hostedCampusControls&&!patientData.hostedRodControls&&!patientData.hostedNumericalControls;}
  function startAlignment(source,owner){if(!alignmentAllowed()||benchmark.running()||alignment.running()||!['hand-touch','hand-ray','controller-ray'].includes(source))return false;const modality=source==='controller-ray'?'controller':'hand';if(!alignment.start(modality,owner,modality==='controller'?1:alignmentGain,performance.now()))return false;travelMode=false;resetTravelGates();alignmentSavedVisibility=mGrp.visible;mGrp.visible=false;alignmentSavedOrigin=head.clone();const R=forward.clone().cross(new THREE.Vector3(0,1,0)).normalize();alignmentProp.position.copy(head).addScaledVector(forward,.53).add(new THREE.Vector3(0,-.28,0)).addScaledVector(R,-.04);alignmentProp.quaternion.setFromAxisAngle(new THREE.Vector3(0,1,0),Math.atan2(-forward.x,-forward.z));alignmentTarget.position.copy(alignmentProp.position).addScaledVector(R,.08);alignmentTarget.quaternion.copy(alignmentProp.quaternion).premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),Math.PI/9));alignmentGroup.visible=true;alignmentGrip=null;alignmentNeutral=false;alignmentPaintAt=-Infinity;scope.velocity=0;scopeSteering=null;grabFeedback='ALIGN SOLID KEYED BLOCK WITH CYAN TARGET / RELEASE THEN SUBMIT';return true;}
  function finishAlignment(reason){if(!alignment.running())return false;alignment.finish(performance.now(),reason,alignmentErrors());alignmentGrip=null;alignmentNeutral=false;alignmentGroup.visible=false;if(alignmentSavedVisibility!==null)mGrp.visible=alignmentSavedVisibility;alignmentSavedVisibility=null;alignmentSavedOrigin=null;return true;}
  function alignmentStep(source,i,valid,held,point,quat){const t=alignment.current();if(!t||source!==t.source||i!==t.owner)return false;alignment.observe(valid);if(!valid){alignmentGrip=null;alignmentNeutral=false;return false;}if(!held){alignmentGrip=null;alignmentNeutral=true;return false;}if(!alignmentGrip){if(!alignmentNeutral)return false;alignmentNeutral=false;if(point.distanceTo(alignmentProp.position)>.065)return false;alignmentGrip={point:point.clone(),q:quat.clone(),p:alignmentProp.position.clone(),orientation:alignmentProp.quaternion.clone()};alignment.grip();}const g=alignmentGrip,delta=quat.clone().multiply(g.q.clone().invert()).normalize(),p=g.p.clone().add(point.clone().sub(g.point).multiplyScalar(t.gain));if(!alignmentSavedOrigin||p.distanceTo(alignmentSavedOrigin)>.90||p.y<alignmentSavedOrigin.y-.75||p.y>alignmentSavedOrigin.y+.15)return true;const q=new THREE.Quaternion().slerp(delta,t.gain).multiply(g.orientation).normalize(),e=alignmentError(alignmentProp.position.toArray(),alignmentProp.quaternion.toArray(),p.toArray(),q.toArray());if(!e)return true;alignment.movement(e.positionMm/1000,e.orientationDeg);alignmentProp.position.copy(p);alignmentProp.quaternion.copy(q);return true;}
  function updateAlignment(now){if(!alignment.running())return;if(!alignmentAllowed()||!alignmentSavedOrigin||head.distanceTo(alignmentSavedOrigin)>.35){finishAlignment('workspace-changed');paint();return;}const t=alignment.current();if(t.source==='controller'){const g=trackedController(t.owner),src=controllerSources[t.owner];if(g&&src?.gamepad?.buttons?.[1]){g.updateWorldMatrix(true,false);alignmentStep('controller',t.owner,true,!!src.gamepad.buttons[1].pressed,g.getWorldPosition(new THREE.Vector3()),g.getWorldQuaternion(new THREE.Quaternion()));}else alignmentStep('controller',t.owner,false,false,null,null);}else if(!handSeen[t.owner])alignmentStep('hand',t.owner,false,false,null,null);if(now-alignmentPaintAt>160){alignmentPaintAt=now;paint();}}
  // HMI10-C/D: passive experiment observer; the original certified source engine retains motion authority.
  function createProcedureTrial(){let trial=null,rows=[],seq=0;const round=x=>Number.isFinite(x)?Math.round(x*100)/100:null;
    function start(config,now){if(trial||!Number.isFinite(now)||!config||!['hand','controller'].includes(config.source)||!Number.isFinite(config.diameterMm)||config.diameterMm<=0||![1,.2,.05].includes(config.gain)||!Number.isFinite(config.startArcMm))return false;trial={...config,id:++seq,start:now,phase:'outbound',last:null,lastSample:null,travel:0,unobservedTransitions:0,samples:0,clear:0,unavailable:0,other:0,blocked:0,branchAttempts:0,wrongBranches:0,interruptions:0,interrupted:false,minMargin:null,endpoint:null,endpointTime:null};return true;}
    function observe(v){if(!trial)return;const t=trial;if(!v.valid){if(!t.interrupted)t.interruptions++;t.interrupted=true;t.last=null;return;}t.interrupted=false;if(!Number.isFinite(v.now)||!Number.isFinite(v.arcMm)||!Number.isFinite(v.segmentId))return;if(t.lastSample!==null&&v.now-t.lastSample<50)return;t.lastSample=v.now;t.samples++;if(v.state==='NO_SAMPLED_INTERFERENCE')t.clear++;else if(v.state==='UNAVAILABLE'||!v.state)t.unavailable++;else t.other++;if(v.state==='NO_SAMPLED_INTERFERENCE'&&Number.isFinite(v.marginMm))t.minMargin=t.minMargin===null?v.marginMm:Math.min(t.minMargin,v.marginMm);if(t.last&&v.now>t.last.now&&v.now-t.last.now<=250){if(v.segmentId===t.last.segmentId)t.travel+=Math.abs(v.arcMm-t.last.arcMm);else t.unobservedTransitions++;}t.last={now:v.now,segmentId:v.segmentId,arcMm:v.arcMm};}
    function blocked(){if(trial)trial.blocked++;}
    function branch(id,accepted){if(trial){trial.branchAttempts++;if(accepted&&id!==1)trial.wrongBranches++;}}
    function mark(v,now){if(!trial||trial.phase!=='outbound'||!Number.isFinite(now)||now<trial.start||v.segmentId!==1||!Number.isFinite(v.positionErrorMm)||!Number.isFinite(v.headingErrorDeg)||!Number.isFinite(v.arcErrorMm))return false;trial.endpoint={positionErrorMm:round(v.positionErrorMm),arcErrorMm:round(v.arcErrorMm),headingErrorDeg:round(v.headingErrorDeg)};trial.endpointTime=now;trial.phase='return';return true;}
    function finish(now,reason,homeArcMm=null){if(!trial||!Number.isFinite(now)||now<trial.start)return false;const t=trial,complete=reason==='submitted'&&t.phase==='return'&&Number.isFinite(homeArcMm);rows.push({protocol:'HMI10_BRONCHOSCOPY_V1',id:t.id,source:t.source,gain:t.gain,steering:t.steering,insertionProfile:t.insertionProfile,diameterMm:t.diameterMm,startArcMm:round(t.startArcMm),targetSegment:1,targetT:.35,completed:complete,reason,elapsedMs:Math.round(now-t.start),outboundMs:t.endpointTime===null?null:Math.round(t.endpointTime-t.start),returnMs:t.endpointTime===null?null:Math.round(now-t.endpointTime),endpoint:t.endpoint,returnErrorMm:round(homeArcMm),sampledWithinSegmentTravelMm:round(t.travel),unobservedSegmentTransitions:t.unobservedTransitions,blockedAdvanceCalls:t.blocked,branchAttempts:t.branchAttempts,wrongAcceptedBranches:t.wrongBranches,trackingInterruptions:t.interruptions,shaftSamples:{total:t.samples,noSampledInterference:t.clear,unavailable:t.unavailable,other:t.other},minReportedMarginMm:round(t.minMargin),effortRating:null,physicalAccuracyVerified:false,competencyValidated:false});if(rows.length>48)rows.shift();trial=null;return true;}
    function rate(id,value){const row=rows.find(x=>x.id===id);if(!row||!row.completed||!Number.isInteger(value)||value<0||value>10)return false;row.effortRating=value;return true;}
    return {start,observe,blocked,branch,mark,finish,rate,current:()=>trial?{...trial,phase:trial.phase}:null,running:()=>!!trial,snapshot:()=>({protocol:'HMI10_BRONCHOSCOPY_V1',results:rows.map(x=>({...x,endpoint:x.endpoint?{...x.endpoint}:null,shaftSamples:{...x.shaftSamples}})),active:!!trial,rawTrajectoryIncluded:false,clinicalValidation:false}),reset(){trial=null;rows=[];seq=0;}};
  }
  function comparativeSummary(selection,align,procedure){const groups=new Map(),median=a=>{const b=a.filter(Number.isFinite).sort((x,y)=>x-y);return b.length?(b[(b.length-1)>>1]+b[b.length>>1])/2:null;};for(const [protocol,records] of [['selection',selection],['alignment',align],['bronchoscopy',procedure]])for(const row of records){const condition=protocol==='selection'?[row.source,row.reachProfile??'unspecified',row.readingMode??null,row.consoleScale??null]:protocol==='alignment'?[row.source,row.gain]:[row.source,row.gain,row.steering,row.insertionProfile,row.diameterMm];const key=JSON.stringify([protocol,...condition]);if(!groups.has(key))groups.set(key,{protocol,condition,rows:[]});groups.get(key).rows.push(row);}return Array.from(groups.values(),g=>{const done=g.rows.filter(x=>x.completed);return {protocol:g.protocol,condition:g.condition,attempted:g.rows.length,completed:done.length,incomplete:g.rows.length-done.length,medianElapsedMs:median(done.map(x=>x.elapsedMs)),medianPositionErrorMm:median(done.map(x=>x.positionErrorMm??x.endpoint?.positionErrorMm)),medianOrientationErrorDeg:median(done.map(x=>x.orientationErrorDeg)),medianHeadingErrorDeg:median(done.map(x=>x.endpoint?.headingErrorDeg)),medianTrackingInterruptions:median(done.map(x=>x.trackingInterruptions)),medianWrongTarget:median(done.map(x=>x.wrongTarget)),medianWrongAcceptedBranches:median(done.map(x=>x.wrongAcceptedBranches)),medianReturnErrorMm:median(done.map(x=>x.returnErrorMm)),medianBlockedAdvanceCalls:median(done.map(x=>x.blockedAdvanceCalls)),medianGripEngagements:median(done.map(x=>x.gripEngagements)),medianConsoleDistanceM:median(done.map(x=>x.consoleDistanceM)),effortResponses:done.filter(x=>Number.isFinite(x.effortRating)).length,medianSelfReportedEffort:median(done.map(x=>x.effortRating)),descriptiveOnly:true};});}
  const procedureTrial=createProcedureTrial();let procedureEffort=null,procedurePaintAt=-Infinity,queuedProcedureAction=null,drainingProcedureAction=false;
  function procedureArc(id,t){const c=pathCurves[id],m=global.PulmoXRReferenceMotion,mm=getMmPerSceneUnit();if(!c||!m||!Number.isFinite(mm)||mm<=0||!Number.isFinite(t))return null;try{const n=m.arc(m.table(c,mm),t);return Number.isFinite(n)?n:null;}catch{return null;}}
  function chooseProcedureInput(preference,current,handsReady,handsPresent,controllersReady){if(preference==='hands')return true;if(preference==='controllers')return false;if(handsReady||handsPresent&&!controllersReady)return true;if(current&&(handsPresent||!controllersReady))return true;return false;}
  function procedureInputFacts(){const src=Array.from(rBro.xr.getSession()?.inputSources||[]),pads=src.filter(x=>!x.hand&&x.gamepad),controllersReady=['left','right'].every(side=>pads.some(x=>x.handedness===side&&currentControllerPose[controllerSources.indexOf(x)]===true));const leftReady=Boolean(handSamples.left?.intent?.ready),rightReady=Boolean(handSamples.right?.intent?.ready);return {controllersReady,leftReady,rightReady,handsReady:leftReady&&rightReady,handsPresent:Boolean(handSamples.left||handSamples.right)};}
  function refreshProcedureInput(){if(mode!=='procedure'||xrPresentation!=='vr'||procedureTrial.running())return;const f=procedureInputFacts(),next=chooseProcedureInput(procedureInputPreference,handProcedure,f.handsReady,f.handsPresent,f.controllersReady);if(next===handProcedure)return;handProcedure=next;procedureInputChanges++;scope.velocity=0;scopeSteering=null;shaftClutch.reset();clutchAxis=null;clutchHeld=false;resetEmbodiedGrip();if(!next)resetControllerRecovery();grabFeedback=next?'HANDS / OPEN HANDS THEN GRASP HANDLE':'CONTROLLERS / RELEASE CONTROLS TO RESUME';paint();}
  function procedureInput(){const f=procedureInputFacts();return handProcedure?{source:'hand',valid:f.handsReady&&deviceVisible}:{source:'controller',valid:f.controllersReady};}
  function trialVideoReady(status,fresh){return status==='live'&&fresh===true;}
  function monitorPresentation(status,fresh,ageMs,nativeActive){return {imageVisible:status==='live'&&!nativeActive&&(fresh===true||Number.isFinite(ageMs)&&ageMs>=0),insertionAllowed:trialVideoReady(status,fresh),stale:status==='live'&&fresh!==true&&Number.isFinite(ageMs)&&ageMs>=0};}
  function referenceVideoReady(){return trialVideoReady(monitorStatus,liveVideo.snapshot(lastFrame||performance.now()).fresh);}
  function procedureTrialAllowed(){return active&&viewerValid&&mode==='procedure'&&getClinMode()==='nav'&&xrPresentation==='vr'&&getMeshMode()==='reference'&&patientMotionAllowed()&&!accessoryDeployed()&&!probeLocked()&&ebusProbe.snapshot().mode==='off'&&channel.snapshot().tool==='none'&&!physicalControl?.snapshot().armed&&!spatialCal.snapshot().armed&&!panelEdit&&!localRecording.snapshot().running;}
  function startProcedureTrial(){if(!procedureTrialAllowed()||procedureTrial.running()||!worldMenu.visible||menuPage!=='hmi-procedure'||!referenceVideoReady()||scope.segId!==0||scope.t<0||scope.t>.03||scope.atBranch||Math.abs(scope.velocity)>.0001||Math.abs(scope.deflH)>.05||Math.abs(scope.deflV)>.05||handHeld||handShaftHeld||clutchHeld||scopeSteering)return false;const input=procedureInput(),arc=procedureArc(0,scope.t);if(!input.valid||arc===null||!SEG_MAP[0]?.children?.includes(1)||!pathCurves[1])return false;const diam=getScopeDiameterMm();let fits;try{fits=global.PulmoXR08.assessLumenClearance({segment:SEG_MAP[1],t:.35,scopeDiameterMm:diam,mmPerSceneUnit:getMmPerSceneUnit()});}catch{return false;}if(!fits?.canAdvance)return false;procedureEffort=null;procedurePaintAt=-Infinity;return procedureTrial.start({source:input.source,gain:input.source==='hand'?handGain:1,steering:input.source==='hand'?handSteeringMode:'controller',insertionProfile:station.snapshot().control,diameterMm:diam,startArcMm:arc},performance.now());}
  function trialEndpoint(){if(scope.segId!==1)return null;const c=pathCurves[1],mm=getMmPerSceneUnit(),p=c.getPoint(.35),basis=ctx.getOpticalBasis?.(),dir=basis?.direction;const arc=procedureArc(1,scope.t),target=procedureArc(1,.35);if(!dir||arc===null||target===null)return null;return {segmentId:1,positionErrorMm:scope.pos.distanceTo(p)*mm,arcErrorMm:Math.abs(arc-target),headingErrorDeg:dir.angleTo(c.getTangent(.35))*180/Math.PI};}
  function stopProcedureTrial(reason){if(!procedureTrial.running())return false;scope.velocity=0;scopeSteering=null;shaftClutch.reset();clutchHeld=false;clutchAxis=null;resetEmbodiedGrip();resetControllerRecovery();const t=procedureTrial.current(),arc=scope.segId===0?procedureArc(0,scope.t):null;return procedureTrial.finish(performance.now(),reason,arc===null?null:Math.abs(arc-t.startArcMm));}
  function trialInputValid(){if(!procedureTrial.running())return true;const t=procedureTrial.current(),i=procedureInput();return i.valid&&i.source===t.source&&procedureTrialAllowed()&&referenceVideoReady()&&getScopeDiameterMm()===t.diameterMm;}
  function observeProcedureTrial(now){if(!procedureTrial.running())return;const t=procedureTrial.current();if(!referenceVideoReady()){stopProcedureTrial('reference-video-unavailable-or-stale');paint();return;}if(!procedureTrialAllowed()||menuPage!=='hmi-procedure'||getScopeDiameterMm()!==t.diameterMm||station.snapshot().control!==t.insertionProfile||(t.source==='hand'&&(handGain!==t.gain||handSteeringMode!==t.steering))){stopProcedureTrial('configuration-or-workspace-changed');paint();return;}const valid=trialInputValid();if(!valid){scope.velocity=0;scopeSteering=null;resetEmbodiedGrip();shaftClutch.reset();clutchHeld=false;clutchAxis=null;}if(!valid||t.lastSample===null||now-t.lastSample>=50)procedureTrial.observe({valid,now,segmentId:scope.segId,arcMm:valid?procedureArc(scope.segId,scope.t):null,state:shaftEvidence.state,marginMm:shaftEvidence.minMarginMm});if(now-procedurePaintAt>250){procedurePaintAt=now;paint();}}
  function researchSummary(){return {schema:'pulmosimu-hmi-comparative/1',groups:comparativeSummary(benchmark.snapshot().results,alignment.snapshot().results,procedureTrial.snapshot().results),localOnly:true,descriptiveOnly:true,physicalValidation:false,rawTrajectoriesIncluded:false};}
  let procedureAnchor=null,clinicalBranchSetup=false;
  function positionPanels(recenter=false){
    if(!viewerValid)return;
    if(mode==='procedure'){
      if(!procedureAnchor||recenter){const spec=patientStation.snapshot().placement;if(recenter&&spec&&!patientStation.zone(head.toArray()).allowed){grabFeedback='RETURN TO HEAD END TO RECENTER';return;}const f=spec?new THREE.Vector3(...spec.basis[1]).negate():forward.clone();procedureAnchor={head:head.clone(),forward:f,right:f.clone().cross(new THREE.Vector3(0,1,0)).normalize()};panelPinned.clear();}
      const a=procedureAnchor,layout=station.snapshot().layout;
      const clinical=xrPresentation==='vr',slots=clinical?instrument.clinicalSlots({focus:monitorFocus,reading:readingMode}):instrument.procedureSlots({layout,focus:monitorFocus,reading:readingMode});
      const audit=spatialExperience.procedureAudit(slots,clinical?(radialEnabled?['monitor',worldMenu.visible?'console':'rail','ebus']:['monitor',worldMenu.visible?'console':'rail']):undefined);if(!audit.layoutClear){grabFeedback='LAYOUT REJECTED / RESTORE STANDARD';return;}
      compositionEvidence={...audit,pinnedWindows:0,layoutEvents:++compositionCount};
      for(const [object,spec] of [[scopeScreen,slots.monitor],[guidePlane,slots.guide],[worldMenu,slots.console],[compactDock,slots.rail],[ebusScreen,slots.ebus]]){
        if(!object)continue;
        object.position.copy(a.head).addScaledVector(a.forward,spec.depth).addScaledVector(a.right,spec.right);object.position.y+=spec.y;object.scale.setScalar(spec.scale);object.lookAt(a.head);object.updateWorldMatrix(true,false);
      }
      return;
    }
    procedureAnchor=null;
    if(worldMenu&&!panelPinned.has(worldMenu)){
      // Independent world-space panel, placed only on intentional layout
      // changes or recenter. It does not follow the viewer every XR frame.
      const p=reachProfiles[reachProfile],sign=panelOffset>0?1:-1;
      worldMenu.position.copy(head).addScaledVector(forward,p.depth).addScaledVector(right,sign*p.side);
      worldMenu.position.y+=p.y;
      worldMenu.scale.setScalar(p.scale*(readingMode?1.24:1));worldMenu.lookAt(head);
      worldMenu.updateWorldMatrix(true,false);
    }
    if(compactDock){const p=reachProfiles[reachProfile],sign=panelOffset>0?1:-1;compactDock.position.copy(head).addScaledVector(forward,p.railDepth).addScaledVector(right,sign*p.railSide);compactDock.position.y+=p.railY;compactDock.lookAt(head);compactDock.updateWorldMatrix(true,false);}
    const pose=station.snapshot().pose;
    function place(object,spec){
      if(!object||panelPinned.has(object))return;
      object.position.copy(head).addScaledVector(forward,spec.depth)
        .addScaledVector(right,spec.right);
      object.position.y+=spec.y;
      object.scale.setScalar(spec.scale*(object===guidePlane&&readingMode?1.18:1));
      object.lookAt(head);object.updateWorldMatrix(true,false);
    }
    if(monitorFocus){
      place(scopeScreen,{depth:1.12,right:.62,y:.16,scale:1.23});
      place(guidePlane,{depth:1.27,right:.91,y:-.62,scale:.88});
    }else{
      place(scopeScreen,pose.monitor);
      place(guidePlane,pose.guide);
    }
    if(radialEnabled&&mode==='procedure')place(ebusScreen,{depth:1.54,right:1.47,y:.10,scale:1});
    composeSpatialWorkspace();
  }
  function composeSpatialWorkspace(){
    if(!active||!viewerValid||panelEdit||xrPresentation==='ar'&&!placed)return;
    const R=forward.clone().cross(new THREE.Vector3(0,1,0)).normalize();
    const project=p=>{const d=p.clone().sub(head);return [d.dot(R),d.y,d.dot(forward)];};
    function corners(obj,min,max){obj.updateWorldMatrix(true,false);const pts=[];for(const a of [min.x,max.x])for(const b of [min.y,max.y])for(const z of [min.z,max.z])pts.push(project(new THREE.Vector3(a,b,z).applyMatrix4(obj.matrixWorld)));return pts;}
    let protectedEnvelope=null;
    if(placed&&boundsCache&&mGrp.visible){
      const half=boundsCache.size.clone().multiplyScalar(.5),center=boundsCache.center;
      protectedEnvelope=spatialExperience.envelope(corners(mGrp,center.clone().sub(half),center.clone().add(half)));
    }
    const entries=[
      {id:'monitor',object:scopeScreen,w:1.03,h:.69,lower:.12,visible:mode==='procedure'},
      {id:'ebus',object:ebusScreen,w:.66,h:.70,lower:.09,visible:mode==='procedure'&&radialEnabled},
      {id:'guide',object:guidePlane,w:.90,h:.60,lower:0,visible:mode==='procedure'&&guideVisible},
      {id:'console',object:worldMenu,w:.82,h:.48,lower:0,visible:worldMenu.visible},
      {id:'rail',object:compactDock,w:.76,h:.112,lower:0,visible:!worldMenu.visible}
    ].filter(e=>e.visible);
    const fixed=[],items=[];
    for(const e of entries){
      const obj=e.object,halfX=e.w/2,halfY=e.h/2;
      if(panelPinned.has(obj)){fixed.push(spatialExperience.envelope(corners(obj,new THREE.Vector3(-halfX,-halfY-e.lower,-.05),new THREE.Vector3(halfX,halfY,.05))));continue;}
      const p=project(obj.position),scale=obj.scale.x;
      const preferred={right:p[0],y:p[1],depth:p[2],scale};
      const sign=e.id==='monitor'||e.id==='guide'?1:panelOffset>0?1:-1;
      const alternatives=e.id==='monitor'?[{right:.91,y:.25,depth:1.40,scale},{right:1.06,y:.32,depth:1.57,scale}]:
        e.id==='ebus'?[{right:1.75,y:.15,depth:1.76,scale},{right:1.28,y:.64,depth:1.65,scale},{right:-1.25,y:.23,depth:1.60,scale}]:
        e.id==='guide'?[{right:1.0,y:-.48,depth:1.48,scale},{right:1.26,y:-.12,depth:1.62,scale},{right:.98,y:-.67,depth:1.52,scale}]:
        e.id==='console'?[{right:sign*.98,y:.08,depth:1.24,scale},{right:sign*1.22,y:.13,depth:1.42,scale},{right:sign*.98,y:.48,depth:1.45,scale}]:
        [{right:sign*.65,y:-.57,depth:1.18,scale},{right:sign*.87,y:-.48,depth:1.28,scale},{right:0,y:-.68,depth:1.25,scale}];
      items.push({id:e.id,preferred,alternatives,width:e.w,height:e.h,lowerExtension:e.lower});
    }
    const result=spatialExperience.compose({items,protectedEnvelope,fixed});
    for(const e of entries){const p=result.poses[e.id];if(!p||panelPinned.has(e.object))continue;const o=e.object;o.position.copy(head).addScaledVector(R,p.right).addScaledVector(forward,p.depth);o.position.y+=p.y;o.scale.setScalar(p.scale);o.lookAt(head);o.updateWorldMatrix(true,false);}
    compositionCount++;compositionEvidence={method:result.method,reports:result.reports,protectedEnvelope,pinnedWindows:fixed.length,layoutEvents:compositionCount,physicalOcclusionVerified:false};
  }
  let lastContact=null;
  function surfaceContact(i,source='controller',radius=source==='hand'?.045:.155){
    const controller=source==='hand'?handProxies[i]:trackedController(i);
    if(!controller||!global.PulmoXRSurface)return {hit:false,reason:'tracker-unavailable'};
    controller.updateMatrixWorld(true);
    const point=controller.getWorldPosition(new THREE.Vector3());
    try{
      const result=global.PulmoXRSurface.contact(THREE,surfaceTarget(),point,
        {radius,maxMeshes:256});
      lastContact={hit:result.hit,reason:result.reason,
        distanceM:result.distanceM};
      return result;
    }catch(error){
      lastContact={hit:false,reason:'surface-test-error',distanceM:null};
      console.warn('PulmoSIMU XR surface contact failed:',String(error?.message||error));
      return lastContact;
    }
  }
  function capture(i){
    const grip=effectiveGrip(i);
    if(!grip||!grab[i]||lobeGrabs[i])return;
    grip.updateMatrixWorld(true);mGrp.updateMatrixWorld(true);
    grab[i].relative.copy(grip.matrixWorld).invert().multiply(mGrp.matrixWorld);
    if(grabSource[i]==='hand'){grab[i].precisionStart={position:mGrp.position.clone(),quaternion:mGrp.quaternion.clone()};}
  }
  function startGrab(i,source='controller',input='grip',nearEvidence=null){
    if(mode==='procedure'&&handProcedure&&source==='controller')return false;if(procedureTrial.running()&&(procedureTrial.current().source!=='controller'||source!=='controller'||!trialInputValid()))return false;
    if(spatialCal.snapshot().armed||benchAligned||examCapture.current()||panelEdit||benchmark.running()||alignment.running())return false;
    const side=controllerSide[i]||controllerSources[i]?.handedness;
    if(source==='controller'&&input==='grip'&&active&&menuPage==='panel-edit'){if(mode==='procedure'){uiFocus[i].capture();scope.velocity=0;grabFeedback='FIXED PROCEDURE LANES / USE SIZE PRESET OR RESET';paint();return false;}const object=selectedPanel();if(startPanelEdit(i,object)){scope.velocity=0;scopeSteering=null;shaftClutch.reset();if(physicalControl?.snapshot().armed)physicalControl.stop('WINDOW_EDIT');grabFeedback='HOLD GRIP / MOVE SELECTED WINDOW';paint();return true;}}
    if(source==='controller'&&mode==='procedure'&&active&&side==='right'){
      if(input!=='grip')return false;
      if(choosePointer(i,'controller').choice.kind==='panel'||uiFocus[i].active()){uiFocus[i].capture();scope.velocity=0;grabFeedback='PANEL FOCUS / RELEASE GRIP';paint();return false;}
      const g=trackedController(i);if(!g)return false;
      g.updateWorldMatrix(true,false);
      scopeSteering={i,origin:g.getWorldQuaternion(new THREE.Quaternion()),
        deflH:scope.deflH,deflV:scope.deflV};
      grabFeedback='RIGHT GRIP / STEERING SOURCE SCOPE';return true;
    }
    if(!active||!placed||mode!=='anatomy'||grab[i]||section)return false;
    const chosen=source==='controller'?choosePointer(i,'controller'):null;
    if(chosen?.choice.kind==='panel'){
      grabFeedback='PANEL TARGETED / USE TRIGGER TO SELECT A CONTROL';
      paint();return false;
    }
    const grip=source==='hand'?handProxies[i]:trackedController(i);
    if(!grip)return false;
    // A near-hand contact is tested against original mesh triangles.
    const near=nearEvidence||surfaceContact(i,source,source==='hand'&&input!=='grasp'?.035:undefined);
    // If the anatomy is beyond arm's reach, pointing + holding either
    // trigger or grip also acquires the ORIGINAL mesh via triangle raycast.
    const remote=!near.hit&&(source==='controller'||(input!=='grasp'&&handRayFresh[i]))
      ?(source==='controller'?chosen.organ:global.PulmoXRRemoteTarget.pick(THREE,handRayObjects[i],surfaceTarget(),{maxDistance:2.5})):null;
    if(!near.hit&&!remote?.hit){
      attempts.rejected++;
      grabFeedback=remote?.reason==='no-anatomy-source'
        ?'NO ANATOMY SOURCE / SELECT REFERENCE'
        :'AIM LASER AT LUNG THEN HOLD TRIGGER OR GRIP';
      lastContact={hit:false,reason:remote?.reason||near.reason||'no-contact',
        distanceM:null};
      paint();return false;
    }
    function markAnchor(){if(source!=='hand'||!near.hit||!near.point)return;const mesh=surfaceTarget().map(o=>o.getObjectByProperty('uuid',near.meshUuid)).find(Boolean);if(mesh){mesh.updateWorldMatrix(true,false);handAnchors[i]={mesh,local:mesh.worldToLocal(new THREE.Vector3(...near.point))};handDirectGrasps++;}}
    if(inspectMode){
      const lobe=lobes.find(l=>l.mesh===remote?.object||l.mesh.uuid===near.meshUuid);
      if(!lobe)return false;
      const members=inspectionUnit==='lung'?lobes.filter(l=>l.id[0]===lobe.id[0]):[lobe];
      if(lobeGrabs.some(g=>g?.members.some(m=>members.includes(m.lobe))))return false;
      grip.updateMatrixWorld(true);
      lobeGrabs[i]={lobe,members:members.map(l=>{l.mesh.updateMatrixWorld(true);return {lobe:l,relative:new THREE.Matrix4().copy(grip.matrixWorld).invert().multiply(l.mesh.matrixWorld)}})};
      grabSource[i]=source;grab[i]={input,method:'lobe-inspection'};markAnchor();selectedLobe=lobe.id;
      grabFeedback='INSPECT / '+lobe.name.toUpperCase();paint();return true;
    }
    if(analogChangedAt)finishViewChange();
    beginViewChange();
    summonGeneration++;summonTween=null;
    const method=near.hit?'near-surface':'distance-ray';
    attempts[near.hit?'acceptedNear':'acceptedRay']++;
    if(source==='controller')attempts[input==='trigger'?'trigger':'grip']++;
    lastContact={hit:true,reason:method,distanceM:remote?.distanceM??near.distanceM??null};
    grabSource[i]=source;
    grab[i]={relative:new THREE.Matrix4(),input,method,startedAt:performance.now(),
      startPosition:mGrp.position.clone(),startQuaternion:mGrp.quaternion.clone()};
    capture(i);
    if(source==='controller')haptic(i,.31,48);
    markAnchor();grabFeedback='HOLD '+input.toUpperCase()+' / '+(source==='hand'?'MOVE HAND':'MOVE CONTROLLER')+' / '+method.toUpperCase();
    if(grab[0]&&grab[1]){
      effectiveGrip(0).updateWorldMatrix(true,false);
      effectiveGrip(1).updateWorldMatrix(true,false);
      const a=effectiveGrip(0).getWorldPosition(new THREE.Vector3());
      const b=effectiveGrip(1).getWorldPosition(new THREE.Vector3());
      gesture={a:a.clone(),b:b.clone(),center:a.clone().add(b).multiplyScalar(.5),
        position:mGrp.position.clone(),quat:mGrp.quaternion.clone(),scale:mGrp.scale.x};handPairRebase=grabSource.every(s=>s==='hand');grabRebase=false;
    }else gesture=null;
    paint();
    return true;
  }
  function updateGrab(){
    if(!grab[0]&&!grab[1]||mode!=='anatomy')return;
    mGrp.parent?.updateMatrixWorld(true);
    if(inspectMode){
      mGrp.updateMatrixWorld(true);
      for(let i=0;i<2;i++){
        const g=lobeGrabs[i];if(!g)continue;
        const grip=effectiveGrip(i);if(!grip)continue;
        grip.updateMatrixWorld(true);
        for(const member of g.members){
          member.lobe.mesh.parent.updateWorldMatrix(true,false);
          const target=new THREE.Matrix4().copy(member.lobe.mesh.parent.matrixWorld).invert().multiply(grip.matrixWorld).multiply(member.relative);
          const p=new THREE.Vector3(),q=new THREE.Quaternion(),s=new THREE.Vector3();target.decompose(p,q,s);
          const offset=p.sub(member.lobe.home);const limit=member.lobe.source?Math.max(.001,new THREE.Vector3(...member.lobe.offset).length()*5):2;if(offset.length()>limit)offset.setLength(limit);
          member.lobe.mesh.position.copy(member.lobe.home).add(offset);member.lobe.mesh.quaternion.copy(q);member.lobe.mesh.updateMatrixWorld(true);
        }
      }return;
    }
    const previousPosition=mGrp.position.clone(),previousOrientation=mGrp.quaternion.clone();
    if(grabRebase){grabRebase=false;for(let i=0;i<2;i++)if(grab[i])capture(i);return;}
    if(grab[0]&&grab[1]&&gesture){
      effectiveGrip(0).updateMatrixWorld(true);effectiveGrip(1).updateMatrixWorld(true);
      const a=effectiveGrip(0).getWorldPosition(new THREE.Vector3()),b=effectiveGrip(1).getWorldPosition(new THREE.Vector3());
      if(grabSource.every(s=>s==='hand')){
        if(a.distanceTo(b)<.08){handPairRebase=true;handPairPauses++;return;}
        if(handPairRebase){gesture={a:a.clone(),b:b.clone(),center:a.clone().add(b).multiplyScalar(.5),position:mGrp.position.clone(),quat:mGrp.quaternion.clone(),scale:mGrp.scale.x};handPairRebase=false;return;}
        const left=handSide[0]==='left'?0:handSide[1]==='left'?1:-1;if(left<0||handSide[1-left]!=='right'){handPairRebase=true;return;}
        const first=left===0?gesture.a:gesture.b,second=left===0?gesture.b:gesture.a;
        const plan=handPrecision.scalePlan(handManip.plan({left:first.toArray(),right:second.toArray(),currentLeft:(left===0?a:b).toArray(),currentRight:(left===0?b:a).toArray(),mode:handTransformMode,axis:handAxis}),handGain);
        if(!plan){handPairRebase=true;handPairPauses++;return;}
        const scaling=limits.clampScale(gesture.scale*plan.scaleRatio,modelExtent()),rotation=new THREE.Quaternion(...plan.quaternion);
        if(orientationLocked)rotation.identity();
        const offset=gesture.position.clone().sub(new THREE.Vector3(...plan.pivot)).applyQuaternion(rotation).multiplyScalar(scaling/gesture.scale);
        mGrp.position.copy(new THREE.Vector3(...plan.target)).add(offset);mGrp.quaternion.copy(rotation).multiply(gesture.quat);mGrp.scale.setScalar(scaling);handPairFrames++;
      }else{
      const initial=gesture.b.clone().sub(gesture.a),current=b.clone().sub(a);
      const sizing=limits.scaleFromHands(gesture.scale,initial.length(),
        current.length(),modelExtent());
      if(!sizing.valid)return;
      const rotation=new THREE.Quaternion().setFromUnitVectors(initial.normalize(),current.normalize());
      const scaling=sizing.scale;
      const offset=gesture.position.clone().sub(gesture.center).applyQuaternion(rotation).multiplyScalar(scaling/gesture.scale);
      mGrp.position.copy(a.add(b).multiplyScalar(.5)).add(offset);
      mGrp.quaternion.copy(rotation).multiply(gesture.quat);
      mGrp.scale.setScalar(scaling);
      }
    }else{
      const i=grab[0]?0:1;
      effectiveGrip(i).updateMatrixWorld(true);
      const matrix=new THREE.Matrix4().multiplyMatrices(effectiveGrip(i).matrixWorld,grab[i].relative);
      matrix.decompose(mGrp.position,mGrp.quaternion,mGrp.scale);
      if(grabSource[i]==='hand'&&grab[i].precisionStart&&handGain!==1){const start=grab[i].precisionStart;mGrp.position.copy(start.position.clone().lerp(mGrp.position,handGain));mGrp.quaternion.copy(start.quaternion.clone().slerp(mGrp.quaternion,handGain));}
    }
    // Keep intended grasp translation without controller-induced rotation.
    if(orientationLocked&&orientationAnchor){
      const proposedCenter=focusWorld();
      mGrp.quaternion.copy(orientationAnchor);
      mGrp.position.add(proposedCenter.sub(focusWorld()));
    }
    // Clamp the visible organ, not its arbitrary scene pivot. This prevents
    // giant scales and allows the grip to move farther within a safe workspace.
    constrainSizeAndFocus();
    if(mGrp.position.distanceToSquared(previousPosition)>.000004||
       mGrp.quaternion.angleTo(previousOrientation)>.004)
      attempts.movedFrames++;
  }
  const handNeutral=[false,false],handIntent=[0,1].map(()=>global.PulmoXRHandIntent.createHand()),handTouch=[0,1].map(()=>global.PulmoXRHandIntent.createTouch()),directHandCapture=[false,false],directHandHover=[null,null],handRayFresh=[false,false],handSide=[null,null];let directPressAt=-Infinity;
  function resetHandIntent(counts=false){queuedProcedureAction=null;drainingProcedureAction=false;if(procedureTrial.running())stopProcedureTrial('tracking-or-mode-reset');if(counts){procedureTrial.reset();procedureEffort=null;}if(alignment.running())finishAlignment('tracking-or-mode-reset');if(counts){alignment.reset();alignmentGain=1;}if(counts)benchmark.reset();else if(benchmark.running())benchmark.finish(performance.now(),'tracking-or-mode-reset');examCapture.end();clearCaliper();if(counts){examCapture.reset();caliperCount=sectionMoves=deckMoves=0;examFinal=null;examPaintAt=-Infinity;}graspGates.forEach(g=>g.reset());handAnchors.fill(null);grabRebase=handPairRebase=false;if(counts){handPairFrames=handPairPauses=handDirectGrasps=0;handTransformMode=handAxis='free';handGain=1;handFeedMm=0;handSteeringMode='wrist';thumbLever.resetCounts();}handIntent.forEach(g=>counts?g.resetCounts():g.reset());handTouch.forEach(g=>counts?g.resetCounts():g.reset());directHandCapture.fill(false);directHandHover.fill(null);handRayFresh.fill(false);handSide.fill(null);handMenuBlocked={left:false,right:false};if(counts)directPressAt=-Infinity;}
  function updateExamVisual(){const enabled=active&&viewerValid&&placed&&mode==='anatomy'&&xrPresentation==='vr';examVisual.visible=enabled;const deckEnabled=enabled&&menuPage==='exam-equipment'&&worldMenu.visible;examDeck.update({visible:deckEnabled,section:section?sectionFraction:null,gainIndex:handPrecision.gains.indexOf(handGain)});if(!enabled||inspectMode||caliperPoints.some(k=>k.role!==getMeshMode()||k.mesh.geometry!==k.geometry||!surfaceTarget().some(o=>o.getObjectByProperty('uuid',k.mesh.uuid))))clearCaliper();
    const coords=caliperPoints.map(k=>mGrp.localToWorld(new THREE.Vector3(...k.model)));for(let i=0;i<2;i++){caliperTips[i].visible=enabled&&!!coords[i];if(coords[i])caliperTips[i].position.copy(coords[i]);}caliperLine.visible=enabled&&coords.length===2;if(coords.length===2){const a=caliperLine.geometry.attributes.position;coords.forEach((v,i)=>a.setXYZ(i,v.x,v.y,v.z));a.needsUpdate=true;}if(!section)sectionHandle.visible=false;}
  function captureLandmark(i,hit=surfaceContact(i,'hand',.035)){if(!hit.hit||!hit.point)return false;const mesh=surfaceTarget().map(o=>o.getObjectByProperty('uuid',hit.meshUuid)).find(Boolean);if(!mesh||!mesh.geometry)return false;if(caliperPoints.length&&caliperPoints[0].mesh!==mesh){grabFeedback='LANDMARKS MUST USE SAME SURFACE / CLEAR TO RESTART';paint();return false;}mGrp.updateWorldMatrix(true,false);const model=mGrp.worldToLocal(new THREE.Vector3(...hit.point)).toArray();caliperPoints.push({mesh,geometry:mesh.geometry,role:getMeshMode(),model});if(caliperPoints.length===2){caliperArmed=false;caliperCount++;const d=caliperDistance();grabFeedback='SURFACE CHORD / '+d.value.toFixed(2)+' '+d.unit.toUpperCase();}else grabFeedback='LANDMARK A / PINCH SECOND SURFACE POINT';paint();return true;}
  function stepExamCapture(i,state,point,occupied){const enabled=!benchmark.running()&&!alignment.running()&&active&&viewerValid&&placed&&mode==='anatomy'&&xrPresentation==='vr'&&!panelEdit&&!benchAligned&&!spatialCal.snapshot().armed;
    const c=examCapture.current();if(c?.owner===i){if(!enabled||!state.ready||!state.pinched||occupied||c.kind==='section'&&(!section||section!==c.context.section||sectionAxis!==c.context.axis)||c.kind!=='section'&&(menuPage!=='exam-equipment'||!worldMenu.visible)||c.kind==='slider'&&(!section||section!==c.context.section)){examCapture.end(i);paint();return true;}const data=examCapture.move(i,point.toArray(),true);if(!data){paint();return true;}const k=data.context;
      if(data.kind==='section'){k.mesh.updateWorldMatrix(true,false);const q=k.mesh.worldToLocal(point.clone()),f=exam.fraction(k.f,q[k.axis]-k.start,k.span);if(f!==null&&f!==sectionFraction){sectionFraction=f;sectionMoves++;updateSection();}}
      else{worldMenu.updateWorldMatrix(true,false);const q=examDeck.local(point);if(q.z<-.015||q.z>.20){examCapture.end(i);paint();return true;}if(data.kind==='slider'){const f=exam.fraction(k.f,q.x-k.start,.24);if(f!==null&&f!==sectionFraction){sectionFraction=f;deckMoves++;updateSection();}}else{const ctr=examDeck.dialCenter(),r=Math.hypot(q.x-ctr.x,q.y-ctr.y);if(r<.012||r>.12){examCapture.end(i);paint();return true;}const ang=Math.atan2(q.y-ctr.y,q.x-ctr.x),delta=exam.angleDelta(k.angle,ang);const n=exam.detent(k.index,-delta);if(n!==null&&handGain!==handPrecision.gains[n]){handGain=handPrecision.gains[n];deckMoves++;}}}return true;}
    if(c)return true;
    if(!enabled||occupied||grab.some(Boolean)||!state.ready||!state.started)return false;
    if(section&&sectionHandle.visible&&point.distanceTo(sectionHandle.position)<.045){const l=lobes.find(l=>l.id===selectedLobe);if(!l)return false;const mesh=l.mesh;mesh.updateWorldMatrix(true,false);const q=mesh.worldToLocal(point.clone()),span=section.bounds.max[sectionAxis]-section.bounds.min[sectionAxis];if(span<=1e-8)return false;return examCapture.begin(i,'section',point.toArray(),{section,mesh,axis:sectionAxis,span,f:sectionFraction,start:q[sectionAxis]});}
    if(menuPage==='exam-equipment'&&worldMenu.visible){const hit=examDeck.candidate(point);if(hit?.kind==='slider'&&section)return examCapture.begin(i,'slider',point.toArray(),{section,f:sectionFraction,start:hit.point[0]});if(hit?.kind==='dial')return examCapture.begin(i,'dial',point.toArray(),{index:handPrecision.gains.indexOf(handGain),angle:hit.angle});}return false;}
  function directPanelContact(point){const candidates=[];for(const surface of [mainSpatialSurface,railSurface,guideSpatialSurface,monitorControlSurface,ebusControlSurface]){let visible=true;for(let p=surface.root;p;p=p.parent)if(!p.visible){visible=false;break;}if(!visible)continue;const hit=surface.touchAt(point);if(hit)candidates.push({...hit,key:surface.root.uuid+'|'+hit.key});}return candidates.sort((a,b)=>Math.abs(a.depth)-Math.abs(b.depth))[0]||null;}
  function updateTrackedHands(frame){
    const now=performance.now();
    handSamples={};handRayFresh.fill(false);
    const session=rBro.xr.getSession(),space=rBro.xr.getReferenceSpace();
    const found=[false,false],valid=[false,false];
    if(session&&space&&frame?.getJointPose){
      for(const source of session.inputSources){
        if(!source.hand)continue;
        // Anatomical hand slots are stable by handedness, independent of controller connection order.
        const i=source.handedness==='left'?0:source.handedness==='right'?1:-1;
        if(i<0)continue;
        found[i]=true;
        const index=source.hand.get('index-finger-tip'),thumb=source.hand.get('thumb-tip');
        if(!index||!thumb)continue;
        const p=frame.getJointPose(index,space),q=frame.getJointPose(thumb,space);
        if(!p?.transform?.position||!q?.transform?.position)continue;
        const a=p.transform.position,b=q.transform.position;
        const joint=name=>{const j=source.hand.get(name),p=j&&frame.getJointPose(j,space)?.transform?.position;return p&&[p.x,p.y,p.z].every(Number.isFinite)?[p.x,p.y,p.z]:null;};
        const palm=joint('middle-finger-phalanx-proximal'),wristPos=joint('wrist'),middle=joint('middle-finger-tip');
        const wristJoint=source.hand.get('wrist'),wristPose=wristJoint&&frame.getJointPose(wristJoint,space),o=wristPose?.transform?.orientation;
        if(!o||![o.x,o.y,o.z,o.w].every(Number.isFinite)||Math.hypot(o.x,o.y,o.z,o.w)<.5)continue;
        const state=handIntent[i].step({id:source,time:now,index:[a.x,a.y,a.z],thumb:[b.x,b.y,b.z],wrist:wristPos,palm,neutral:Boolean(middle&&palm&&Math.hypot(...middle.map((x,k)=>x-palm[k]))>.035)});
        if(!state.valid)continue;
        if(state.sourceChanged){if(alignment.current()?.source==='hand'&&alignment.current()?.owner===i)alignmentStep('hand',i,false,false,null,null);if(panelEdit?.source==='hand'&&panelEdit.i===i)stopPanelEdit('tracking-loss');examCapture.end(i);graspGates[i].reset();if(grabSource[i]==='hand')release(i,'hand');handGrasped[i]=false;handPinched[i]=false;handTouch[i].reset();resetEmbodiedGrip(true);if(handSide[i])handMenuBlocked[handSide[i]]=false;}
        handSide[i]=source.handedness;
        const pA=new THREE.Vector3(...state.index),pB=new THREE.Vector3(...state.thumb);
        const proxy=handProxies[i];
        // Use this frame's real target-ray pose, even if the runtime did
        // not emit a Three controller-connected event for hand input.
        const targetPose=source.targetRaySpace&&frame.getPose?.(source.targetRaySpace,space)?.transform;
        if(targetPose?.position&&targetPose?.orientation&&[targetPose.position.x,targetPose.position.y,targetPose.position.z,targetPose.orientation.x,targetPose.orientation.y,targetPose.orientation.z,targetPose.orientation.w].every(Number.isFinite)){
          handRayFresh[i]=true;const h=handRayObjects[i];h.position.set(targetPose.position.x,targetPose.position.y,targetPose.position.z);
          h.quaternion.set(targetPose.orientation.x,targetPose.orientation.y,targetPose.orientation.z,targetPose.orientation.w);
          h.matrix.compose(h.position,h.quaternion,h.scale);h.matrixWorldNeedsUpdate=true;h.updateMatrixWorld(true);
        }
        proxy.position.copy(pA).add(pB).multiplyScalar(.5);
        const palmJoint=source.hand.get('middle-finger-phalanx-proximal');const palmPose=palmJoint&&frame.getJointPose(palmJoint,space)?.transform?.position;
        if(handGrasped[i])proxy.position.set(...state.palm);
        const wrist=source.hand.get('wrist');
        const w=wrist?frame.getJointPose(wrist,space):null;
        if(w?.transform?.orientation){
          const o=w.transform.orientation;
          proxy.quaternion.set(o.x,o.y,o.z,o.w).normalize();
        }else proxy.quaternion.identity();
        proxy.updateMatrixWorld(true);valid[i]=true;
        handSeen[i]=true;
        updateHandVisual(i,source,frame,space);if(handSamples[source.handedness])handSamples[source.handedness].intent=state;
        if(contactMarkers[i])contactMarkers[i].visible=false;
        handNeutral[i]=state.ready;
        const pressed=!handGrasped[i]&&state.pinched;
        // While an instrument or anatomy is held, do not acquire a UI surface.
        const toolNear=nearInstrumentIntent(source.handedness,state);const occupied=Boolean(grab[i]||handGrasped[i]||toolNear||(handProcedure&&(source.handedness==='right'?handHeld:handShaftHeld)));
        if(alignment.running()&&alignmentStep('hand',i,state.ready,pressed,proxy.position,proxy.quaternion)){directHandCapture[i]=true;directHandHover[i]=null;handMenuBlocked[source.handedness]=true;handTouch[i].reset();graspGates[i].reset();handPinched[i]=pressed;continue;}
        if(stepHandPanel(i,state,proxy.position,occupied,now)){directHandCapture[i]=true;directHandHover[i]=null;handMenuBlocked[source.handedness]=true;handTouch[i].reset();graspGates[i].reset();handPinched[i]=pressed;continue;}
        if(stepExamCapture(i,state,proxy.position,occupied)){directHandCapture[i]=true;directHandHover[i]=null;handTouch[i].reset();graspGates[i].reset();handPinched[i]=pressed;continue;}
        const tipBase=joint('index-finger-phalanx-proximal'),extended=Boolean(tipBase&&Math.hypot(...state.index.map((v,k)=>v-tipBase[k]))>.035);
        const near=(!occupied&&xrPresentation==='vr'&&placed&&!panelEdit)?directPanelContact(pA):null;
        const touch=handTouch[i].step({contact:near,valid:!occupied&&state.ready,eligible:extended&&!pressed});
        directHandCapture[i]=Boolean(near||touch.capture);directHandHover[i]=touch.hover??null;
        if(directHandCapture[i]){handMenuBlocked[source.handedness]=true;scope.velocity=0;scopeSteering=null;if(touch.action&&now-directPressAt>=200){directPressAt=now;attempts.menuActions++;activate(touch.action,'hand-touch',i);}}
        if(!directHandCapture[i]&&pressed&&!handPinched[i]&&handNeutral[i]){
          const anatomyNear=mode==='anatomy'&&placed&&!occupied?surfaceContact(i,'hand',.035):null;
          const hit=!anatomyNear?.hit&&handRayFresh[i]&&!occupied?panelIntersection(rayFrom(i,'hand')):null;
          if(caliperArmed&&mode==='anatomy'&&!inspectMode&&!occupied&&!grab.some(Boolean)&&anatomyNear?.hit){captureLandmark(i,anatomyNear);directHandCapture[i]=true;directHandHover[i]=null;graspGates[i].reset();}
          else if(hit){handMenuBlocked[source.handedness]=true;scope.velocity=0;if(hit.action){attempts.menuActions++;activate(hit.action,'hand-ray',i);}else{grabFeedback='PANEL SURFACE / NO CONTROL SELECTED';paint();}}
          else if(caliperArmed&&mode==='anatomy'){grabFeedback='NO NEAR SURFACE / PINCH ON ANATOMY OR CANCEL CALIPER';paint();}
          else if(mode==='anatomy'&&!occupied){
            if(xrPresentation==='ar'&&!placed){confirmOrManualMR();}
            else if(handRayFresh[i]||anatomyNear?.hit)startGrab(i,'hand','pinch',anatomyNear);
          }else if(mode==='procedure'&&!procedureTrial.running()&&!handProcedure&&scope.atBranch&&!accessoryDeployed()&&!probeLocked()){
            confirmAimedBranch();
          }
        }else if(!pressed&&handPinched[i]&&grabSource[i]==='hand')release(i,'hand');
        handPinched[i]=pressed;if(!pressed&&!directHandCapture[i])handMenuBlocked[source.handedness]=false;
        // A closed-hand grasp is separate from pinch/menu input and only acquires near anatomy.
        const closed=!benchmark.running()&&!alignment.running()&&mode==='anatomy'&&placed&&!pressed&&upgrade.grasp({wrist:wristPos,palm,index:pA.toArray(),middle:joint('middle-finger-tip'),ring:joint('ring-finger-tip'),pinky:joint('pinky-finger-tip'),thumb:pB.toArray(),held:handGrasped[i]});
        const graspEdge=graspGates[i].step({valid:mode==='anatomy'&&placed&&state.ready&&!directHandCapture[i]&&!pressed,closed,open:!closed&&Boolean(middle&&palm&&Math.hypot(...middle.map((x,k)=>x-palm[k]))>.045),time:now});
        if(graspEdge&&!handGrasped[i]&&!grab[i]&&handNeutral[i]&&!directHandCapture[i]){proxy.position.set(...state.palm);proxy.updateMatrixWorld(true);const near=surfaceContact(i,'hand',.045);if(near.hit){startGrab(i,'hand','grasp',near);handGrasped[i]=grabSource[i]==='hand';}}
        if(!closed&&handGrasped[i]){release(i,'hand','grasp');handGrasped[i]=false;}
      }
    }
    for(let i=0;i<2;i++)if(!found[i]||!valid[i]){
      if(panelEdit?.source==='hand'&&panelEdit.i===i){stopPanelEdit('tracking-loss');paint();}if(examCapture.end(i))paint();graspGates[i].reset();if(handSeen[i]){health.event('handTrackingLost');handIntent[i].step();resetEmbodiedGrip(true);}if(handSide[i])handMenuBlocked[handSide[i]]=false;handSide[i]=null;directHandHover[i]=null;
      handSeen[i]=false;handPinched[i]=true;handGrasped[i]=false;handNeutral[i]=false;handIntent[i].reset();handTouch[i].reset();directHandCapture[i]=false;
      if(contactMarkers[i])contactMarkers[i].visible=false;
      if(grabSource[i]==='hand')release(i,'hand');
    }
  }
  function updateSteering(){
    if(!trialInputValid()){scopeSteering=null;scope.velocity=0;return;}
    if(mode!=='procedure'||!patientMotionAllowed()||probeLocked()||!scopeSteering||physicalControl?.snapshot().armed||accessoryDeployed())return;
    const {i,origin,deflH,deflV}=scopeSteering;
    const controller=trackedController(i);
    if(!controller||!controllerSources[i]){
      // Disconnected input must not retain steering or insertion commands.
      scopeSteering=null;scope.velocity=0;
      health.event('controllerTrackingLost');
      return;
    }
    controller.updateWorldMatrix(true,false);
    const orientation=controller.getWorldQuaternion(new THREE.Quaternion());
    // Change in controller orientation relative to the moment of grasp.
    // This is a VR input mapping to the ORIGINAL scope deflection state,
    // not an assertion of mechanical shaft/knob or force-feedback realism.
    const delta=origin.clone().invert().multiply(orientation);
    const euler=new THREE.Euler().setFromQuaternion(delta,'YXZ');
    scope.deflH=instrument.rateLimit(scope.deflH,safe(-1,1,deflH+euler.y/0.65),Math.min(.05,(performance.now()-(scopeSteering.lastUpdate||performance.now()))/1000));
    scope.deflV=instrument.rateLimit(scope.deflV,safe(-1,1,deflV-euler.x/0.65),Math.min(.05,(performance.now()-(scopeSteering.lastUpdate||performance.now()))/1000));
    scopeSteering.lastUpdate=performance.now();
  }
  function rayFrom(i,kind='auto'){
    const hand=kind==='hand'||kind==='auto'&&handSeen[i]&&handRayFresh[i];const source=hand?handRayObjects[i]:hands[i];if(!source||(hand?!(handSeen[i]&&handRayFresh[i]):!currentControllerRay[i]))return null;
    source.updateMatrixWorld(true);
    tempMatrix.identity().extractRotation(source.matrixWorld);
    ray.ray.origin.setFromMatrixPosition(source.matrixWorld);
    ray.ray.direction.set(0,0,-1).applyMatrix4(tempMatrix).normalize();
    ray.near=0;ray.far=4;
    return ray;
  }
  function panelIntersection(r){
    if(!r)return null;
    const candidates=[];
    for(const panel of [
      {object:worldMenu,actions:actionHitbox,role:'menu'},
      {object:guidePlane,actions:guideHitboxes,role:'procedure-guide'},
      {object:compactDock,actions:railActions,role:'compact-command-rail'},
      {object:scopeScreen?.visible?monitorToolbar:null,actions:monitorActions,role:'monitor-controls'},
      {object:scopeScreen?.visible?monitorFrame:null,actions:[],role:'endoscopy-monitor'},
      {object:ebusScreen.visible?ebusToolbar:null,actions:ebusActions,role:'ebus-controls'},
      {object:ebusScreen.visible?ebusFrame:null,actions:[],role:'ebus-monitor'}
    ]){
      if(!panel.object?.visible)continue;
      let visible=true;for(let p=panel.object.parent;p;p=p.parent)if(!p.visible){visible=false;break;}if(!visible)continue;
      panel.object.updateWorldMatrix(true,false);
      const surface=panel.object.userData.spatialSurface;
      const physical=surface?surface.hit(r):null;
      const hit=surface?physical?.hit:r.intersectObject(panel.object,false)[0];
      if(!hit?.uv||!Number.isFinite(hit.distance))continue;
      const x=hit.uv.x,y=1-hit.uv.y;
      const item=panel.actions.find(a=>surface?physical?.id===a.id:(x>=a.u&&x<=a.u+a.w&&y>=a.v&&y<=a.v+a.h));
      candidates.push({action:item&&!item.disabled?item.id:null,
        distance:hit.distance,point:hit.point.clone(),x,y,role:panel.role});
    }
    // EQ07: equipment participates in the same nearest-hit pointer router.
    if(campusActive&&campus?.group.visible&&viewerValid&&!campusPending){
      const zone=currentCampusZone();
      for(const panel of campus.controls||[]){
        if(panel.zone!==zone||!panel.object.visible)continue;
        panel.object.updateWorldMatrix(true,false);
        const hit=r.intersectObject(panel.object,false)[0];
        if(!hit?.uv||!Number.isFinite(hit.distance)||hit.distance>3.5)continue;
        const x=hit.uv.x,y=1-hit.uv.y;
        const item=panel.actions.find(a=>x>=a.u&&x<=a.u+a.w&&y>=a.v&&y<=a.v+a.h);
        const allowed=item&&campusEquipmentAllowed(zone,item.id);
        candidates.push({action:allowed?'equipment:'+item.id:null,distance:hit.distance,point:hit.point.clone(),x,y,role:'campus-equipment'});
      }
    }
    // Research image sections are true interactable 3D surfaces. Their
    // first-hit depth blocks controller rays from grabbing lung triangles
    // behind a visible CT plane. A pane is never an instrument target.
    if(ctSpatial?.snapshot().visible){
      const ctHit=r.intersectObject(ctSpatial.group,true)[0];
      if(ctHit&&Number.isFinite(ctHit.distance))
        candidates.push({action:null,distance:ctHit.distance,
          point:ctHit.point.clone(),role:'ct-source-section'});
    }
    return candidates.sort((a,b)=>a.distance-b.distance)[0]||null;
  }
  function choosePointer(i,kind='auto'){
    const raycast=rayFrom(i,kind);
    if(!raycast)return {panel:null,organ:null,choice:{kind:'none'}};
    const panel=panelIntersection(raycast);
    const organ=mode==='anatomy'
      ?global.PulmoXRRemoteTarget.pick(THREE,kind==='hand'||kind==='auto'&&handSeen[i]&&handRayFresh[i]?handRayObjects[i]:hands[i],surfaceTarget(),{maxDistance:3.5})
      :null;
    const choice=global.PulmoXRSpatialTarget.choose({panel,anatomy:organ,mode});
    return {panel,organ,choice};
  }
  function findPanelHit(r){return panelIntersection(r)?.action||null}
  function summon(){
    if(benchAligned)return;
    if(patientReturn)return;
    if(!viewerValid||mode!=='anatomy'||grab.some(Boolean))return;
    const bounds=sourceBounds();
    const targetScale=Math.min(mGrp.scale.x,.43/bounds.size.x,.50/bounds.size.y);
    const center=head.clone().addScaledVector(forward,.83).add(new THREE.Vector3(0,-.07,0));
    const dest=center.clone().sub(bounds.center.clone()
      .multiplyScalar(targetScale).applyQuaternion(mGrp.quaternion));
    summonTween={startedAt:performance.now(),durationMs:450,
      from:mGrp.position.clone(),to:dest,fromScale:mGrp.scale.x,toScale:targetScale};
    grabFeedback='SUMMONING SOURCE ANATOMY INTO REACH';paint();
  }
  function updateSummon(){
    if(!summonTween||!active||mode!=='anatomy'||grab.some(Boolean))return;
    const t=safe(0,1,(performance.now()-summonTween.startedAt)/summonTween.durationMs);
    const ease=1-Math.pow(1-t,3);
    mGrp.position.copy(summonTween.from).lerp(summonTween.to,ease);
    mGrp.scale.setScalar(summonTween.fromScale+(summonTween.toScale-summonTween.fromScale)*ease);
    constrainSizeAndFocus();
    if(t>=1)summonTween=null;
  }
  function pickFromScene(r){
    const targets=surfaceTarget();
    const hits=r.intersectObjects(targets,true).filter(h=>h.object.visible);
    if(!hits.length)return false;
    const obj=hits[0].object;
    const pathology=Object.values(ctx.pathoMeshes||{}).find(p=>p.mesh===obj||p.mesh.children.includes(obj));
    if(pathology)showToast('REFERENCE PATHOLOGY · '+pathology.label.split('\n')[0],'info');
    if(mode==='anatomy')summon();
    return true;
  }
  function confirmOrManualMR(){
    if(mrPlacement.snapshot().hitAvailable&&!mrQuality.snapshot().stableCandidate){grabFeedback='HOLD VIEW STEADY ON REAL SURFACE';paint();return false;}
    const result=mrPlacement.confirm();
    if(result.accepted){grabFeedback='SURFACE CONFIRMATION / ALIGNING NEXT FRAME';paint();return true;}
    // A deliberate trigger/pinch places a visibly unregistered model if
    // hit-testing is unsupported. Never equate it with a detected surface.
    const state=mrPlacement.snapshot().state;
    if(state==='unsupported'||state==='scanning'){
      mrPlacement.preview();mGrp.visible=true;frameGroup();
      grabFeedback='MANUAL MR PLACEMENT / UNREGISTERED';paint();return true;
    }
    grabFeedback='MR INITIALIZING / TRY AGAIN';paint();return false;
  }
  function onTrigger(i){
    const sideNow=controllerSide[i]||controllerSources[i]?.handedness;
    if(sideNow==='right'&&(spatialCal.snapshot().armed||performance.now()-calibrationCaptureAt<450))return;
    if(!active||!viewerValid||!rayFrom(i,'controller')||panelEdit||uiFocus[i].active()||!selectGates[i].accept(performance.now()))return;
    const chosen=choosePointer(i,'controller');
    const side=controllerSide[i]||controllerSources[i]?.handedness||'unknown';
    if(chosen.choice.kind==='panel'){
      uiFocus[i].capture();scope.velocity=0;scopeSteering=null;
      // The same nearest-hit decision is used by hover, grip and select.
      if(chosen.choice.action){
        attempts.menuActions++;
        haptic(i,.23,40);
        activate(chosen.choice.action,'controller-ray',i);
      }else{grabFeedback='POINT AT A PANEL CONTROL';paint()}
      return;
    }
    if(mode==='anatomy'&&xrPresentation==='ar'&&!placed){
      confirmOrManualMR();return;
    }
    if(mode==='anatomy'){
      // The SELECT trigger is an actual hold-to-manipulate action.
      // A short unmoved tap summons the same original mesh within reach.
      startGrab(i,'controller','trigger');
    }else if(mode==='procedure'){
      if(handProcedure)return;
      if(procedureTrial.running()){if(procedureTrial.current().source==='controller'&&trialInputValid()&&scope.atBranch)confirmAimedBranch();return;}
      const intent=deviceLab.triggerIntent({atBranch:scope.atBranch,side,tool:channel.snapshot().tool});
      if(intent==='BRANCH'){if(!accessoryDeployed()&&!probeLocked())confirmAimedBranch();else{grabFeedback='RETRACT ACCESSORY BEFORE NAVIGATION';paint();}}
      else if(intent==='ACCESSORY'){actuateAccessory();paint();}
      else if(intent==='CLINICAL')fireAction();
    }
  }
  const modes=['nav','biopsy','measure','annotate'];
  function accessoryDeployed(){return channel.snapshot().extensionMm>0;}
  function probeLocked(){return ebusProbe.snapshot().shaftLocked;}
  function probeBasis(extension=ebusProbe.snapshot().extensionMm){const b=global.PulmoXRVideoScope.poseBasis(THREE,scope.dir,scope.roll,scope.deflH,scope.deflV,CFG.deflMax),mm=getMmPerSceneUnit()*(ctx.getReferenceMotionFactor?.()||1);return global.PulmoXREBUS.probePose({origin:scope.pos.toArray(),forward:b.direction.toArray(),right:b.right.toArray(),up:b.up.toArray(),extensionMm:extension,rollRad:ebusProbe.snapshot().rollRad,mmPerUnit:mm});}
  function probeClearance(extension){try{return global.PulmoXREBUS.clearance({pose:probeBasis(extension),extensionMm:extension,field:ctx.getLumenField?.(),mmPerUnit:getMmPerSceneUnit()*(ctx.getReferenceMotionFactor?.()||1)});}catch{return false;}}
  function feedProbe(delta){if(delta>0&&!patientMotionAllowed())return false;if(mode!=='procedure'||getMeshMode()!=='reference'||channel.snapshot().tool!=='none'||physicalControl?.snapshot().armed)return false;const ok=ebusProbe.feed(delta,probeClearance);if(probeLocked()){scope.velocity=0;scopeSteering=null;}radialLast=-Infinity;return ok;}
  function driveProbe(point,closed,valid,dt,q){const local=point?new THREE.Vector3(...point).sub(videoScope.group.position).applyQuaternion(q.clone().invert()).toArray():null;const near=Boolean(local&&Math.hypot(local[0]-.10,local[1]+.012,local[2])<.065);const p=probeGrip.step({valid,closed,near,point:local,axis:[-1,0,0],dt});if(p.held&&p.deltaMm)feedProbe(p.deltaMm);}
  function selectEBUS(next){if(mode!=='procedure'||getMeshMode()!=='reference'||physicalControl?.snapshot().armed||channel.snapshot().tool!=='none'){grabFeedback='EMPTY WORKING CHANNEL AND DISARMED REFERENCE REQUIRED';return false;}if(!ebusProbe.select(next)){grabFeedback='RETRACT PROBE BEFORE MODE CHANGE';return false;}radialEnabled=next!=='off';radialLast=-Infinity;probeGrip.reset();ebusScreen.visible=radialEnabled;if(!radialEnabled){panelPinned.delete(ebusScreen);if(panelTarget==='ebus')panelTarget='monitor';ultrasoundTower.hide();}positionPanels();return true;}
  function checkAccessory(length,open){
    const state=channel.snapshot();
    const frame=ctx.getReferenceMotionFrame?.()||mGrp;
    frame.updateWorldMatrix(true,false);camScope.updateMatrixWorld(true);
    const worldPerMm=frame.getWorldScale(new THREE.Vector3()).x/getMmPerSceneUnit();
    return upgrade.accessoryClearance({lengthMm:length,diameterMm:state.odMm,worldPerMm,sourceMmPerUnit:getMmPerSceneUnit(),open,field:ctx.getLumenField?.(),toSource:p=>frame.worldToLocal(new THREE.Vector3(...p).applyMatrix4(camScope.matrixWorld)).toArray()});
  }
  function actuateAccessory(){const state=channel.snapshot();if(state.tool==='forceps'&&!state.jawsOpen&&state.extensionMm>=3){accessoryEvidence=checkAccessory(state.extensionMm,true);if(!accessoryEvidence.allowed){grabFeedback='ACCESSORY CLEARANCE / '+accessoryEvidence.state;return;}}channel.action();}
  function activate(action,inputSource=null,inputOwner=null){
    if((alignment.running()||benchmark.running()||examCapture.current()||panelEdit?.source==='hand')&&/^(proc-|hmi-review|effort-)/.test(action))return;
    if(!drainingProcedureAction&&['hand-touch','hand-ray'].includes(inputSource)&&mode==='procedure'&&(action==='proc-start'||procedureTrial.running()&&/^(proc-mark|proc-submit|guide-branch[0-2])$/.test(action))){if(!queuedProcedureAction)queuedProcedureAction={action,inputSource,inputOwner};return;}
    if(procedureTrial.running()){const sourceOk=trialInputValid()&&(procedureTrial.current().source==='hand'?['hand-touch','hand-ray'].includes(inputSource):inputSource==='controller-ray');if((action==='proc-mark'||action==='proc-submit')&&(!sourceOk||!referenceVideoReady()||clutchHeld||handHeld))return;if(action==='proc-mark'){if(Math.abs(scope.velocity)>.0001||handShaftHeld||scopeSteering)return;const v=trialEndpoint();if(v&&procedureTrial.mark(v,performance.now())){scope.velocity=0;grabFeedback='TARGET RECORDED / WITHDRAW TO ENTRY';}paint();return;}if(action==='proc-submit'){if(procedureTrial.current().phase!=='return'||scope.segId!==0||scope.t>.03||Math.abs(scope.velocity)>.0001||handShaftHeld||scopeSteering)return;stopProcedureTrial('submitted');paint();return;}if(action==='proc-cancel'||action==='exit'||action==='dock-exit'){stopProcedureTrial('cancelled');if(action==='proc-cancel'){paint();return;}}else if(!/^guide-branch[0-2]$/.test(action))return;else if(!trialInputValid()||(procedureTrial.current().source==='hand'?!['hand-touch','hand-ray'].includes(inputSource):inputSource!=='controller-ray'))return;}
    if(action==='proc-open'){if(mode!=='procedure'||xrPresentation!=='vr'||getMeshMode()!=='reference')return;menuPage='hmi-procedure';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='proc-start'){const i=procedureInput();if((i.source==='hand'?['hand-touch','hand-ray'].includes(inputSource):inputSource==='controller-ray')&&startProcedureTrial())grabFeedback='REFERENCE TRIAL / LEFT MAIN BRONCHUS AT SOURCE PARAMETER 0.35';else grabFeedback='START AT TRACHEAL ENTRY / CENTER TIP / EMPTY CHANNEL / TWO TRACKED INPUTS';paint();return;}
    if(action==='proc-mark'||action==='proc-submit'||action==='proc-cancel')return;
    if(action==='hmi-review'){if(!active||!viewerValid||xrPresentation!=='vr'||patientData.hostedRodControls)return;menuPage='hmi-review';actionHitbox=panelLayouts[menuPage];procedureEffort=null;paint();return;}
    if(action==='effort-down'||action==='effort-up'){const last=procedureTrial.snapshot().results.at(-1);if(last?.completed)procedureEffort=Math.max(0,Math.min(10,(procedureEffort??last.effortRating??5)+(action==='effort-up'?1:-1)));paint();return;}
    if(action==='effort-save'){const last=procedureTrial.snapshot().results.at(-1);if(last?.completed&&procedureEffort!==null)procedureTrial.rate(last.id,procedureEffort);paint();return;}
    if(action==='hmi-review-back'){menuPage=mode==='procedure'?'hmi-procedure':'hand-control';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(alignment.running()){if(action==='align-submit'){if(alignmentGrip||!alignment.current()?.grips)return;finishAlignment('submitted');paint();return;}if(action==='align-cancel'||action==='exit'||action==='dock-exit'){finishAlignment('cancelled');if(action==='align-cancel'){paint();return;}}else return;}
    if(action==='align-open'){if(mode!=='anatomy'||xrPresentation!=='vr'||benchmark.running()||!viewerValid||section||caliperArmed||benchAligned||spatialCal.snapshot().armed||patientData.hostedCampusControls||patientData.hostedRodControls||patientData.hostedNumericalControls)return;menuPage='hmi-alignment';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='align-gain'){const gs=handPrecision.gains;alignmentGain=gs[(gs.indexOf(alignmentGain)+1)%gs.length];paint();return;}
    if(action==='align-start'){if(startAlignment(inputSource,inputOwner))paint();return;}
    if(action==='align-submit'||action==='align-cancel')return;
    if((examCapture.current()||panelEdit?.source==='hand')&&!['exit','dock-exit'].includes(action))return;
    if(benchmark.running()){if(menuPage==='hmi-benchmark'&&/^bench-target-[A-D]$/.test(action)){benchmark.select(action.slice(-1),inputSource,inputOwner,performance.now());paint();return;}if(action==='bench-cancel'||action==='exit'||action==='dock-exit'){benchmark.finish(performance.now(),'cancelled');if(action==='bench-cancel'){paint();return;}}else return;}
    if(action==='bench-open'){if(mode!=='anatomy'||xrPresentation!=='vr'||!viewerValid||!placed||benchAligned||spatialCal.snapshot().armed||physicalControl?.snapshot().armed||grab.some(Boolean)||caliperArmed)return;menuPage='hmi-benchmark';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='bench-start'){if(menuPage!=='hmi-benchmark'||mode!=='anatomy'||!viewerValid||!placed||!worldMenu.visible||panelEdit||examCapture.current()||grab.some(Boolean))return;if(benchmark.start(inputSource,inputOwner,performance.now(),{reachProfile,readingMode,consoleDistanceM:worldMenu.getWorldPosition(new THREE.Vector3()).distanceTo(head),consoleScale:worldMenu.scale.x})){travelMode=false;resetTravelGates();scope.velocity=0;scopeSteering=null;grabFeedback='SELECTION TRIAL / USE THE SAME INPUT PATH';}else grabFeedback='START USING HAND TOUCH, HAND RAY OR CONTROLLER';paint();return;}
    if(action==='bench-cancel'||action.startsWith('bench-target-'))return;
    if(patientData.hostedRodControls){if(action==='rod-cycle'){patientData.hostedRodControls.cycle();paint();return;}if(!['reset','exit','dock-exit','dock-open','dock-recenter','console-collapse','console-reading'].includes(action))return;}
    grabFeedback='MENU SELECTED / '+String(action||'').toUpperCase();
    if(active){for(const surface of [mainSpatialSurface,railSurface,guideSpatialSurface,monitorControlSurface,ebusControlSurface])surface.press(action,performance.now());}
    if(typeof action==='string'&&action.startsWith('equipment:')){
      const id=action.slice(10),zone=currentCampusZone();
      if(!campusEquipmentAllowed(zone,id)){grabFeedback='EQUIPMENT ACTION UNAVAILABLE';paint();return;}
      activate(id);return;
    }
    if(action==='console-collapse'){worldMenu.visible=false;compactDock.visible=true;hoverPanels.fill(null);stopPanelEdit();positionPanels();paint();return;}
    if(action==='console-reading'){readingMode=!readingMode;panelPinned.delete(worldMenu);panelPinned.delete(guidePlane);positionPanels();contextActions++;paint();return;}
    if(action==='dock-channel'||action==='monitor-station'){if(mode!=='procedure')return;menuPage=action==='dock-channel'?'channel':'station';actionHitbox=panelLayouts[menuPage];worldMenu.visible=true;compactDock.visible=false;positionPanels();contextActions++;paint();return;}
    if(action==='dock-guide'||action==='monitor-guide'||action==='procedure-navigation'){if(mode!=='procedure')return;if(xrPresentation==='vr'){menuPage='procedure-navigation';actionHitbox=panelLayouts[menuPage];guidePlane.visible=false;worldMenu.visible=true;compactDock.visible=false;}else{guideVisible=!guideVisible;guidePlane.visible=guideVisible;positionPanels();}contextActions++;paint();return;}
    if(action==='branch-settings'){if(mode==='procedure'&&xrPresentation==='vr'&&scope.atBranch&&!procedureTrial.running()){clinicalBranchSetup=true;scope.velocity=0;scopeSteering=null;menuPage='procedure-input';actionHitbox=panelLayouts[menuPage];paint();}return;}
    if(action==='procedure-home'){clinicalBranchSetup=false;menuPage='station';actionHitbox=panelLayouts.station;worldMenu.visible=true;paint();return;}
    if(action==='monitor-console'){if(mode!=='procedure')return;worldMenu.visible=!worldMenu.visible;compactDock.visible=!worldMenu.visible;hoverPanels.fill(null);paint();return;}
    if(action==='monitor-quality'){activate('station-video');return;}
    if(action==='scope-setup'){menuPage='scope-setup';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='scope-setup-back'){menuPage='station';actionHitbox=panelLayouts.station;paint();return;}
    if(action==='scope-profile'){if(mode==='procedure'&&patientMotionAllowed()&&!accessoryDeployed()&&!probeLocked()&&!physicalControl?.snapshot().armed){const sizes=[2.8,3.8,4.2,6],next=sizes[(sizes.indexOf(getScopeDiameterMm())+1)%sizes.length];if(!ctx.setScopeDiameterMm?.(next))grabFeedback='WITHDRAW TO TRACHEAL ENTRY BEFORE EXCHANGING SCOPE';else grabFeedback='REFERENCE SCOPE SELECTED / '+next.toFixed(1)+' MM';}paint();return;}
    if(action==='monitor-recenter'){if(mode==='procedure'){stopPanelEdit();positionPanels(true);paint();}return;}
    if(action==='scope-center-tip'){if(mode==='procedure'&&patientMotionAllowed()&&!accessoryDeployed()&&!probeLocked()&&!physicalControl?.snapshot().armed){scope.velocity=0;scopeSteering=null;scope.deflH=0;scope.deflV=0;scope.junctionPose=null;updateScope();grabFeedback='TIP CENTERED / REFERENCE AXIS / NO INSERTION';}paint();return;}
    if(action==='monitor-focus'){if(mode!=='procedure')return;monitorFocus=!monitorFocus;panelPinned.delete(scopeScreen);panelPinned.delete(guidePlane);positionPanels();contextActions++;paint();return;}
    if(action==='dock-open'){if(mode==='anatomy'){stopPanelEdit();panelPinned.delete(worldMenu);}worldMenu.visible=true;compactDock.visible=false;positionPanels();paint();return;}
    if(action==='dock-mode'){setMode(mode==='anatomy'?'procedure':'anatomy');paint();return;}
    if(action==='dock-recenter'){if(patientData.hostedRodControls){frameGroup();paint();return;}if(xrPresentation==='ar'){worldMenu.visible=true;menuPage='mr';actionHitbox=panelLayouts.mr;positionPanels();}else frameGroup();paint();return;}
    if(action==='dock-exit'){void rBro.xr.getSession()?.end();return;}
    if(action==='more'||action==='back'||action==='precision'||action==='back-expert'){stopPanelEdit();
      menuPage=action==='more'||action==='back-expert'?'advanced':
        action==='precision'?(mode==='procedure'?'station':'precision'):'primary';
      actionHitbox=panelLayouts[menuPage];hoverPanels.fill(null);
      paint();return;
    }
    if(action==='mr-confirm'&&xrPresentation==='ar'){
      if(!mrQuality.snapshot().stableCandidate){grabFeedback='HOLD VIEW STEADY ON REAL SURFACE';paint();return;}
      const result=mrPlacement.confirm();
      grabFeedback=result.accepted?'SURFACE SELECTED / CONFIRMING':
        'NO REAL SURFACE HIT / SELECT UNREGISTERED PREVIEW';
      paint();return;
    }
    if(action==='mr-reposition'&&xrPresentation==='ar'){
      invalidateBench();clearSpatialCalibration();
      release(0);release(1);scope.velocity=0;
      placed=false;mGrp.visible=false;mrAnchorFault=false;mrQuality.reset();mrPlacement.reposition();
      if(mrReticle)mrReticle.visible=false;
      grabFeedback='MR SCAN / AIM HEADSET AT A REAL SURFACE';
      paint();return;
    }
    if(action==='mr-preview'&&xrPresentation==='ar'){
      invalidateBench();
      mrAnchorFault=false;mrQuality.reset();mrPlacement.preview();mGrp.visible=true;
      frameGroup();grabFeedback='UNREGISTERED FLOATING PREVIEW / NOT ROOM ANCHORED';
      paint();return;
    }
    if(action==='mr-status'&&xrPresentation==='ar'){
      grabFeedback='MR / '+mrPlacement.snapshot().state.toUpperCase()+
        ' / '+mrPlacement.snapshot().anchorStatus.toUpperCase()+' / PLANES '+environmentEvidence.planes;
      paint();return;
    }
    if(action==='guide'&&mode==='anatomy'){menuPage='section';actionHitbox=panelLayouts.section;paint();return;}
    if(action==='hosted-room-open'){openCampusScience();return;}
    if(action==='hosted-room-prev'||action==='hosted-room-next'||action==='hosted-room-load'){const h=patientData.hostedCampusControls;if(!h)return;const q=h.snapshot(),list=global.PulmoHostedCampus.roomRoutes(q,currentCampusZone());if(q.pending||!list.length)return;if(action==='hosted-room-load'){const dest=list.find(x=>x.id===hostedDestination);if(dest&&dest.id!==q.routeId)h.request(dest.id);}else{let i=list.findIndex(x=>x.id===hostedDestination);if(i<0)i=0;hostedDestination=list[(i+(action==='hosted-room-next'?1:-1)+list.length)%list.length].id;}paint();return;}
    if(action==='hosted-fields'){if(patientData.hostedNumericalControls){menuPage='numerical';actionHitbox=panelLayouts.numerical;paint();}return;}
    if(action==='hosted-stations'){menuPage='hosted-stations';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='hosted-prev'||action==='hosted-next'||action==='hosted-transfer'){const h=patientData.hostedCampusControls;if(!h)return;const q=h.snapshot();const current=q.routes.findIndex(x=>x.id===hostedDestination);if(action==='hosted-transfer'){if(hostedDestination&&!q.pending){const dest=q.routes.find(x=>x.id===hostedDestination);if(campusActive&&dest&&dest.station!==currentCampusZone())campusTransfer(dest.station);else h.request(hostedDestination);}}else{const i=(Math.max(0,current)+(action==='hosted-next'?1:-1)+q.routes.length)%q.routes.length;hostedDestination=q.routes[i]?.id;}paint();return;}
    if(action==='inspect'&&campusActive&&patientData.hostedCampusControls){openCampusScience();return;}
    if(action==='inspect'){menuPage=patientData.hostedCampusControls?'hosted-stations':patientData.hostedNumericalControls?'numerical':'inspection';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action.startsWith('numerical-')){const n=patientData.hostedNumericalControls;if(!n)return;try{const f=action==='numerical-field-prev'?n.field(-1):action==='numerical-field-next'?n.field(1):action==='numerical-time-prev'?n.time(-1):action==='numerical-time-next'?n.time(1):n.snapshot();grabFeedback=f.quantity.toUpperCase()+' · '+f.unit+(f.time_s===null?'':' · '+f.time_s+' S');}catch(e){grabFeedback='NUMERICAL FIELD UNAVAILABLE';}paint();return;}
    if(action==='inspect-toggle'){if(inspectMode&&inspectionUnit==='lung'){inspectionUnit='lobe';spreadLobes('lobe');}else{inspectionUnit='lobe';setInspection(!inspectMode);}paint();return;}
    if(action==='inspect-spread'){spreadLobes('lobe');paint();return;}
    if(action==='inspect-lungs'){if(getMeshMode()==='reference')spreadLobes('lung');else if(patientData.fieldOverlay){const v=patientData.fieldOverlay.toggle();grabFeedback=(v?'FIELD VISIBLE / ':'FIELD HIDDEN / ')+patientData.fieldOverlay.quantity.toUpperCase()+' · '+patientData.fieldOverlay.unit;}paint();return;}
    if(action==='inspect-restore'){setInspection(false);paint();return;}
    if(action==='inspect-isolate'){filterLobes();paint();return;}
    if(action==='exam-open'){if(mode!=='anatomy')return;menuPage='exam';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='exam-equipment'){if(mode!=='anatomy')return;menuPage='exam-equipment';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='caliper-arm'){if(mode!=='anatomy'||inspectMode||grab.some(Boolean)||section||benchAligned)return;clearCaliper();caliperArmed=true;grabFeedback='PINCH TWO POINTS ON SAME ANATOMICAL SURFACE';paint();return;}
    if(action==='caliper-clear'){clearCaliper();paint();return;}
    if(action==='section-open'){menuPage='section';actionHitbox=panelLayouts.section;paint();return;}
    if(action==='section-back'){clearSection();menuPage='inspection';actionHitbox=panelLayouts.inspection;paint();return;}
    if(action==='section-toggle'){toggleSection();paint();return;}
    if(action==='section-axis'){sectionAxis=['x','y','z'][(['x','y','z'].indexOf(sectionAxis)+1)%3];updateSection();paint();return;}
    if(action==='section-prev'||action==='section-next'){sectionFraction=safe(.05,.95,sectionFraction+(action==='section-next'?.1:-.1));updateSection();paint();return;}
    if(action==='panel-shift'){if(mode==='procedure'){positionPanels(true);paint();return;}panelPinned.delete(worldMenu);panelOffset=panelOffset===0?1.44:0;positionPanels();paint();return;}
    if(action==='panel-edit-open'){panelTarget=mode==='procedure'?'monitor':'menu';menuPage='panel-edit';actionHitbox=panelLayouts['panel-edit'];paint();return;}
    if(action==='panel-select'){const targets=mode==='procedure'?(radialEnabled?['monitor','ebus','guide','menu']:['monitor','guide','menu']):['menu'];panelTarget=targets[(targets.indexOf(panelTarget)+1)%targets.length];paint();return;}
    if(action==='panel-size'){if(mode==='procedure'){if(panelTarget==='monitor')monitorFocus=!monitorFocus;else if(panelTarget==='menu')readingMode=!readingMode;else{grabFeedback='FIXED GUIDE AND EBUS SIZE / PROTECTED DISPLAY';paint();return;}positionPanels();paint();return;}const object=selectedPanel();if(object?.visible){object.scale.setScalar(object.scale.x>=1.25?.75:Math.min(1.3,object.scale.x+.15));panelPinned.add(object);}paint();return;}
    if(action==='panel-reset'){stopPanelEdit();panelPinned.clear();panelOffset=0;positionPanels(true);paint();return;}
    if(action==='panel-reach'){if(mode!=='anatomy'||xrPresentation!=='vr'||!viewerValid||panelEdit||benchAligned||spatialCal.snapshot().armed||grab.some(Boolean))return;const profiles=['standard','near','seated'];reachProfile=profiles[(profiles.indexOf(reachProfile)+1)%profiles.length];panelPinned.delete(worldMenu);positionPanels();grabFeedback='REACH PROFILE / '+reachProfile.toUpperCase()+' / GEOMETRIC PRESET';paint();return;}
    if(action==='panel-compose'){if(panelEdit)return;panelPinned.clear();positionPanels(true);grabFeedback=mode==='procedure'?'FIXED PROCEDURE LANES RESTORED':'WORKSPACE ARRANGED';paint();return;}
    if(action==='regional-toggle'){regionalDisplay=!regionalDisplay;regionalLast=-Infinity;paint();return;}
    if(action==='workspace-open'){menuPage='workspace';actionHitbox=panelLayouts.workspace;paint();return;}
    if(action==='workspace-options'){menuPage='workspace-options';actionHitbox=panelLayouts['workspace-options'];paint();return;}
    if(action==='travel-toggle'){toggleTravel();return;}
    if(action.startsWith('workspace-')){moveWorkspace(action.slice(10));paint();return;}
    if(action==='imaging-open'){menuPage='imaging';actionHitbox=panelLayouts.imaging;paint();return;}
    if(action==='imaging-back'){menuPage='channel';actionHitbox=panelLayouts.channel;paint();return;}
    if(action==='radial-toggle'){selectEBUS(ebusProbe.snapshot().mode==='off'?'radial':'off');paint();return;}
    if(action==='ebus-mode'){selectEBUS(ebusProbe.snapshot().mode==='convex'?'radial':'convex');paint();return;}
    if(action==='ebus-open'){menuPage='ebus';actionHitbox=panelLayouts.ebus;paint();return;}
    if(action==='ebus-feed'||action==='ebus-retract'){feedProbe(action==='ebus-feed'?2:-2);grabFeedback=ebusProbe.snapshot().status;paint();return;}
    if(action==='ebus-roll'){ebusProbe.rotate(Math.PI/12);radialLast=-Infinity;paint();return;}
    if(action==='radial-coupling'){radialCoupling=radialCoupling==='air'?'ideal-fluid':'air';radialLast=-Infinity;paint();return;}
    if(action==='radial-range'){radialRange=radialRange===20?10:radialRange===10?30:20;radialLast=-Infinity;paint();return;}
    if(action==='motion-toggle'){motionEnabled=false;ctx.setReferenceMotion?.(1);grabFeedback='REGIONAL RESPIRATORY DEFORMATION NOT AVAILABLE';paint();return;}
    if(action==='channel-open'){menuPage='channel';actionHitbox=panelLayouts.channel;paint();return;}
    if(action==='channel-back'){menuPage='station';actionHitbox=panelLayouts.station;paint();return;}
    if(action==='optics-toggle'){if(depthOpticsAvailable){opticsEnabled=!opticsEnabled;lastFeed=0;}else grabFeedback='DEPTH OPTICS UNAVAILABLE / RAW SOURCE';paint();return;}
    if(action==='channel-cycle'){if(ebusProbe.snapshot().mode!=='off'){grabFeedback='STOW EBUS BEFORE CHANGING CHANNEL TOOL';paint();return;}if(mode==='procedure'&&getMeshMode()==='reference'){channel.cycle();accessoryEvidence={state:'NOT_CHECKED'};}paint();return;}
    if(action==='channel-extend'||action==='channel-retract'){if(ebusProbe.snapshot().mode!=='off'){grabFeedback='EBUS ACTIVE / CHANNEL RESERVED';paint();return;}if(mode==='procedure'&&getMeshMode()==='reference'){if(action==='channel-retract')channel.extend(-2);else{const state=channel.snapshot();accessoryEvidence=checkAccessory(Math.min(12,state.extensionMm+2),state.jawsOpen);if(accessoryEvidence.allowed){channel.extend(2);scope.velocity=0;scopeSteering=null;if(physicalControl?.snapshot().armed)physicalControl.stop('ACCESSORY_DEPLOYED');}else grabFeedback='ACCESSORY CLEARANCE / '+accessoryEvidence.state;}}paint();return;}
    if(action==='channel-action'){if(ebusProbe.snapshot().mode!=='off')return;if(mode==='procedure'&&getMeshMode()==='reference')actuateAccessory();paint();return;}
    if(action==='device-visible'){deviceVisible=!deviceVisible;paint();return;}
    if(action==='airway-map'){routeVisible=!routeVisible;updateRouteOverlay();paint();return;}
    if(action==='optical-light'){opticalIndex=(opticalIndex+1)%opticalModes.length;const p=opticalModes[opticalIndex];ctx.setEndoscopeLighting?.(p.gain,p.glare);grabFeedback='ENDOSCOPE LIGHT / '+p.name;lastFeed=0;paint();return;}
    if(action==='view'&&xrPresentation==='ar'&&mode==='anatomy'){
      menuPage='mr';actionHitbox=panelLayouts.mr;hoverPanels.fill(null);
      paint();return;
    }
    if(action==='view'&&mode==='procedure'){
      menuPage='station';actionHitbox=panelLayouts.station;hoverPanels.fill(null);
      paint();return;
    }
    if(action==='campus-nav'&&campusActive){menuPage='campus';actionHitbox=panelLayouts.campus;paint();return;}
    if(action==='anatomy'&&campusActive&&mode==='anatomy'&&menuPage==='primary'){openCampusScience();return;}
    if(action.startsWith('morph-')||action==='physics-reset'||action.startsWith('bench-')){
      if(!campusActive||mode!=='anatomy'||!campusScience.permitted(currentCampusZone(),action)){grabFeedback='STATION ACTION NOT AVAILABLE HERE';paint();return;}
      campusScienceError=null;try{if(action==='morph-prev'||action==='morph-next')campusMorphIndex=(campusMorphIndex+SEGS.length+(action==='morph-next'?1:-1))%SEGS.length;
      else if(action==='physics-reset'){if(!global.PulmoXRReferencePhysics?.reset)throw Error('R3 solver unavailable');physicsSnapshot=global.PulmoXRReferencePhysics.reset();campus?.updatePhysiology?.(null);}
      else{campusBench=null;campusBench=campusScience.benchmark(action.slice(6));}
      grabFeedback='REFERENCE COMPUTATION / NO PATIENT CALIBRATION';}catch(e){campusScienceError=String(e.message||e).slice(0,120);grabFeedback='COMPUTATION UNAVAILABLE';}paint();return;
    }
    if(action==='view'&&campusActive){menuPage='campus';actionHitbox=panelLayouts.campus;paint();return;}
    if(action.startsWith('campus-')&&campusActive){campusTransfer(action.slice(7));paint();return;}
    if(action==='view'){
      const modeNext=stage.snapshot().mode==='studio'?'focus':'studio';
      stage.setMode(modeNext);stage.root.getObjectByName('xr-architectural-datums').visible=false;laboratory.root.visible=modeNext==='studio'&&!campusActive;if(patientReturn)plinth.visible=false;chamber.visible=modeNext==='focus';floor.material.opacity=modeNext==='focus'?.25:0;
      grabFeedback=modeNext==='focus'?'FOCUS WORKSPACE / MINIMAL CONTEXT':
        'SPATIAL STUDIO / ARCHITECTURAL CONTEXT';
      paint();return;
    }
    if(action==='tool-proxy'){
      const current=toolProxy.snapshot().enabled;
      toolProxy.set(!current);
      grabFeedback=!current?
        '6DOF CONTROLLER PROXY / NOT A CALIBRATED INSTRUMENT':
        'CONTROLLER PROXY HIDDEN';
      paint();return;
    }
    if(action==='trace-clear'){
      replay.clear();
      traceButton.textContent='LOAD INSTRUMENT TRACE';
      grabFeedback='LOCAL MEASUREMENT TRACE CLEARED';
      paint();return;
    }
    if(action==='body-toggle'){bodyEnabled=!bodyEnabled;paint();return;}
    if(action==='hand-procedure'){const options=['auto','hands','controllers'];procedureInputPreference=options[(options.indexOf(procedureInputPreference)+1)%3];refreshProcedureInput();grabFeedback='INPUT PREFERENCE / '+procedureInputPreference.toUpperCase();paint();return;}
    if(action==='hand-gain'){if(grab.some(Boolean)||handHeld)return;const gs=handPrecision.gains;handGain=gs[(gs.indexOf(handGain)+1)%gs.length];grabFeedback='HAND MOTION GAIN '+handGain+'X';paint();return;}
    if(action==='hand-steering'){if(handHeld)return;handSteeringMode=handSteeringMode==='lever'?'wrist':'lever';resetEmbodiedGrip();scope.velocity=0;grabFeedback='HAND STEERING / '+handSteeringMode.toUpperCase();paint();return;}
    if(action==='hand-control-open'){menuPage=mode==='procedure'?'procedure-input':'hand-control';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='hand-control-back'){menuPage=mode==='procedure'?'station':'precision';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='spatial-open'){menuPage='spatial-cal';actionHitbox=panelLayouts['spatial-cal'];paint();return;}
    if(action==='spatial-pivot'||action==='spatial-jig'){if(mode!=='anatomy'||!viewerValid){grabFeedback='CALIBRATE IN ANATOMY MODE';paint();return;}try{invalidateBench();release(0);release(1);spatialCal.begin(action==='spatial-pivot'?'pivot':'jig');showPassiveProxy=true;grabFeedback='ARM CAPTURE / RIGHT TRIGGER AT LANDMARK';}catch(e){grabFeedback=e.message;}paint();return;}
    if(action==='spatial-capture'){spatialCal.arm();paint();return;}
    if(action==='spatial-align'){alignBench();paint();return;}
    if(action==='spatial-proxy'){showPassiveProxy=!showPassiveProxy;paint();return;}
    if(action==='spatial-planes'){planeMaskEnabled=xrPresentation==='ar'&&!planeMaskEnabled;if(!planeMaskEnabled)planeMask.clear();paint();return;}
    if(action==='spatial-clear'){invalidateBench();clearSpatialCalibration();grabFeedback='CALIBRATION CLEARED / UNREGISTERED';paint();return;}
    if(action==='spatial-viewpoint'){moveWorkspace('viewpoint');paint();return;}
    if(action==='spatial-back'){menuPage=xrPresentation==='ar'?'mr':'advanced';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='patient-open'){menuPage='patient';actionHitbox=panelLayouts.patient;paint();return;}
    if(action==='patient-toggle'){if(patientReturn){if(probeLocked()||accessoryDeployed()||physicalControl?.snapshot().armed){grabFeedback='RETRACT ACCESSORY BEFORE LEAVING STATION';paint();return;}leavePatientStation();grabFeedback='REFERENCE EXPLORATION RESTORED';}else enterPatientStation();paint();return;}
    if(action==='patient-view'){if(patientReturn){patientView=nextPatientView(patientView);patientStation.setView(patientView);}paint();return;}
    if(action==='patient-back'){menuPage='station';actionHitbox=panelLayouts.station;paint();return;}
    if(action==='research-open'){
      menuPage='research';actionHitbox=panelLayouts.research;hoverPanels.fill(null);grabFeedback='READ-ONLY LOCAL SNAPSHOT / REFERENCE SCOPE UNCHANGED';paint();return;
    }
    if(action==='research-clear'){
      researchLoadEpoch++;researchSnapshot=null;researchCanvas=null;grabFeedback='RESEARCH SNAPSHOT CLEARED';paint();return;
    }
    if(action==='session-review-open'){menuPage='session-review';actionHitbox=panelLayouts['session-review'];paint();return;}
    if(action==='record-start'){if(mode!=='procedure'||xrPresentation!=='vr'||getMeshMode()!=='reference'||!viewerValid){grabFeedback='REFERENCE VR PROCEDURE REQUIRED';paint();return;}if(localRecording.snapshot().sampleCount&&!localRecording.snapshot().running){grabFeedback='EXPORT OR CLEAR PREVIOUS RECORDING FIRST';paint();return;}if(!localRecording.snapshot().running)localRecording.start(lastFrame||performance.now());grabFeedback='LOCAL MOTION RECORDING ACTIVE';paint();return;}
    if(action==='record-stop'){stopRecording();const p=localRecording.packet();if(p)loadRecordedReview(p);paint();return;}
    if(action==='record-clear'){reviewEpoch++;stopRecording('CLEARED');localRecording.clear();loadRecordedReview(null);paint();return;}
    if(action==='record-share'){if(localShare)stopLocalShare();else beginLocalShare();paint();return;}
    if(action==='review-prev'||action==='review-next'){stepReview(action==='review-next'?10:-10);paint();return;}
    if(action==='review-play'){if(reviewPacket){reviewPlaying=!reviewPlaying;reviewStart=lastFrame||performance.now();reviewBase=reviewPacket.samples[reviewIndex].t_ms;if(reviewIndex===reviewPacket.samples.length-1){reviewIndex=0;reviewBase=reviewPacket.samples[0].t_ms;reviewEngine.draw(reviewCanvas,reviewPacket.samples,0);}}paint();return;}
    if(action==='review-back'){menuPage=mode==='procedure'?'station':'research';actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='haptic-open'){menuPage='haptic-lab';actionHitbox=panelLayouts['haptic-lab'];paint();return;}
    if(action==='haptic-cue'){cueEngine.set(!cueEngine.snapshot().enabled);paint();return;}
    if(action==='haptic-arm'){if(mode!=='procedure'||xrPresentation!=='vr'||!physicalControl?.snapshot().armed||!sensorObserver.snapshot(performance.now()).motion){grabFeedback='FRESH CALIBRATED LOCAL INSTRUMENT REQUIRED';paint();return;}hapticDryRun.arm();grabFeedback='LOCAL DRY RUN / RELEASE LEFT GRIP FIRST';paint();return;}
    if(action==='haptic-stop'){hapticDryRun.stop();paint();return;}
    if(action==='haptic-back'){menuPage='trace';actionHitbox=panelLayouts.trace;paint();return;}
    if(action==='suite-open'){menuPage='suite-science';actionHitbox=panelLayouts[menuPage];hoverPanels.fill(null);grabFeedback='IN-ROOM SCIENTIFIC CONSOLE / PROCEDURE RETAINED';paint();return;}
    if(action==='suite-back'){menuPage='station';actionHitbox=panelLayouts.station;hoverPanels.fill(null);paint();return;}
    if(action==='measured-open'){measuredReplay.pause(performance.now());measuredReturnPage=['suite-science','campus-physiology-science','research'].includes(menuPage)?menuPage:'research';menuPage='measured';actionHitbox=panelLayouts.measured;hoverPanels.fill(null);grabFeedback='LOCAL MEASURED RESPIRATION / NO GEOMETRY COUPLING';paint();return;}
    if(action==='computed-open'){measuredReplay.pause(performance.now());menuPage='computed-physiology';actionHitbox=panelLayouts[menuPage];hoverPanels.fill(null);paint();return;}
    if(action==='computed-back'){menuPage='suite-science';actionHitbox=panelLayouts[menuPage];hoverPanels.fill(null);paint();return;}
    if(action==='computed-channel'){computedReview.stepChannel();paint();return;}
    if(action==='computed-prev'||action==='computed-next'){computedReview.stepTime(action==='computed-next'?1:-1);paint();return;}
    if(action==='computed-clear'){computedEpoch++;computedReview.clear();paint();return;}
    if(action==='measured-back'){measuredReplay.pause(performance.now());menuPage=measuredReturnPage;actionHitbox=panelLayouts[menuPage];paint();return;}
    if(action==='measured-play'){if(measuredReplay.snapshot().playing)measuredReplay.pause(performance.now());else measuredReplay.play(performance.now());paint();return;}
    if(action==='measured-prev'||action==='measured-next'){measuredReplay.step(action==='measured-next'?1:-1);paint();return;}
    if(action==='measured-clear'){measuredLoadEpoch++;measuredReplay.clear();paint();return;}
    if(action==='trace-open'){
      replay.pause(performance.now());
      menuPage='trace';actionHitbox=panelLayouts.trace;hoverPanels.fill(null);
      grabFeedback=replay.snapshot().loaded?'EXTERNAL TRACE / READ-ONLY INSPECTION':
        'IMPORT A MEASURED TRACE BEFORE ENTERING XR';
      paint();return;
    }
    if(action==='trace-back'){
      replay.pause(performance.now());
      menuPage='station';actionHitbox=panelLayouts.station;hoverPanels.fill(null);
      paint();return;
    }
    if(action==='trace-play'||action==='trace-pause'||
       action==='trace-prev'||action==='trace-next'){
      if(!replay.snapshot().loaded){
        grabFeedback='NO INDEPENDENT MEASURED TRACE LOADED';
        paint();return;
      }
      if(action==='trace-play')replay.play(performance.now());
      if(action==='trace-pause')replay.pause(performance.now());
      if(action==='trace-prev')replay.step(-1);
      if(action==='trace-next')replay.step(1);
      grabFeedback='READ-ONLY TRACE / ORIGINAL BRONCHOSCOPE UNCHANGED';
      paint();return;
    }
    if(action==='display-path'){
      const evidence=nativeLayersOptIn?(nativeQuad?.snapshot()||displayPath.snapshot()):{actualDisplayPath:'SAME_CONTEXT_OFFSCREEN_WEBGL_RENDER_TARGET',reason:'PHYSICAL_ACCEPTANCE_COMPATIBILITY_MODE'};
      grabFeedback='DISPLAY / '+evidence.actualDisplayPath+' / '+evidence.reason;
      showToast('XR display: '+evidence.reason+' · safe source-image fallback','info');
      paint();return;
    }
    if(action==='station-layout'||action==='station-video'||
       action==='station-optics'||action==='station-control'){
      const key=action.split('-')[1];
      station.next(key==='video'?'video':key);
      const settings=station.snapshot();
      if(key==='layout'){panelPinned.clear();positionPanels();}
      if(key==='video'){
        scopeTarget.setSize(settings.capture.width,settings.capture.height);
        // Explicit video changes also re-arm a failed renderer and reset the
        // previous setting's CPU-cost samples.
        monitorStatus='not-started';monitorRetryAt=0;lastFeed=0;liveVideo.reset();monitorImage.visible=false;
        monitorBudget=instrument.videoCadenceGovernor();videoIntervalFloor=0;
      }
      if(key==='optics'){
        camScope.fov=settings.fovDegrees;camScope.updateProjectionMatrix();
      }
      grabFeedback='PROCEDURE STATION / '+key.toUpperCase()+' UPDATED';
      paint();return;
    }
    if(action==='hand-transform'||action==='hand-axis'){if(mode!=='anatomy'||grab.some(Boolean))return;const list=action==='hand-transform'?handManip.modes:handManip.axes;if(action==='hand-transform')handTransformMode=list[(list.indexOf(handTransformMode)+1)%list.length];else handAxis=list[(list.indexOf(handAxis)+1)%list.length];grabFeedback='TWO HANDS / '+handTransformMode.toUpperCase()+' / AXIS '+handAxis.toUpperCase();paint();return;}
    if(action==='undo'||action==='redo'){
      if(!stepViewHistory(action))grabFeedback='NO '+action.toUpperCase()+' VIEW AVAILABLE';
      paint();return;
    }
    if(action==='pivot'){
      pivotMode=pivotMode==='center'?'origin':'center';
      grabFeedback='VIEW ROTATION PIVOT / '+pivotMode.toUpperCase();paint();return;
    }
    if(action==='axis'){
      const axisList=['yaw','pitch','roll','locked'];
      axisMode=axisList[(axisList.indexOf(axisMode)+1)%axisList.length];
      orientationLocked=axisMode==='locked';
      orientationAnchor=orientationLocked?mGrp.quaternion.clone():null;
      grabFeedback=orientationLocked?'ORIENTATION LOCKED / POSITION AND SCALE STILL ACTIVE':
        'VIEW ROTATION AXIS / '+axisMode.toUpperCase();
      paint();return;
    }
    if(action==='ct-axis'){
      ctAxis=['axial','coronal','sagittal'][
        (['axial','coronal','sagittal'].indexOf(ctAxis)+1)%3];
      paint();return;
    }
    if(action==='ct-prev'||action==='ct-next'){
      if(ctSpatial)ctSpatial.step(ctAxis,action==='ct-next'?1:-1);
      paint();return;
    }
    if(action==='ct-sections'){
      if(inspectMode&&lobes.some(l=>l.source)){setInspection(false);}
      if(ctSpatial)ctSpatial.setVisible(!ctSpatial.snapshot().visible);
      paint();return;
    }
    if(action==='anatomy')setMode('anatomy');
    if(action==='procedure')setMode('procedure');
    if(action==='reset')frameGroup();
    if(action==='scale'){
      const study=getCTStudy?.();
      if(study&&getMeshMode()==='patient'){
        if(inspectMode)setInspection(false);
        try{
          if(!ctSpatial)ctSpatial=global.PulmoXRCTSpatial.create(THREE,mGrp,study);
          ctSpatial.setVisible(true);ctAxis='axial';menuPage='ct';
          actionHitbox=panelLayouts.ct;
          grabFeedback='VERIFIED CT VOXELS / MPR INSPECTION, NOT SEGMENTED TISSUE';
        }catch(error){showToast('Spatial CT unavailable: '+String(error.message||error),'warn')}
      }else if(!setSourceScale()){
        showToast('Source scale requires eligible original co-framed metadata','warn');
      }
    }
    if(action==='tool')setClinMode(modes[(modes.indexOf(getClinMode())+1)%modes.length]);
    if(action==='guide'&&mode==='procedure'&&xrPresentation==='vr'){activate('procedure-navigation');return;}
    if(action==='guide'){
      guideVisible=!guideVisible;
      if(guidePlane)guidePlane.visible=mode==='procedure'&&guideVisible;positionPanels();
    }
    if(action==='guide-hide'){guideVisible=false;if(guidePlane)guidePlane.visible=false;positionPanels()}
    if(mode==='procedure'&&!accessoryDeployed()&&!probeLocked()&&!physicalControl?.snapshot().armed&&action==='scope-forward'){advance(.045);scope.velocity=0;}
    if(mode==='procedure'&&!accessoryDeployed()&&!probeLocked()&&!physicalControl?.snapshot().armed&&action==='scope-back'){retract(.045);scope.velocity=0;}
    if(action==='guide-next')guideStep=Math.min(4,guideStep+1);
    if(action==='guide-prev')guideStep=Math.max(0,guideStep-1);
    if(action==='guide-tool'){
      setClinMode(modes[(modes.indexOf(getClinMode())+1)%modes.length]);
      guideActions++;
    }
    if(action==='guide-branch0'||action==='guide-branch1'||action==='guide-branch2'){
      const index=Number(action.slice(-1));
      const current=global.PulmoXRProcedureGuide.describe({
        segmentId:scope.segId,segment:SEG_MAP[scope.segId],segments:SEG_MAP,
        position:scope.t,atBranch:scope.atBranch,clinicalMode:getClinMode(),
        clearance:clearanceState(),monitorStatus,guideStep});
      if(current.branches[index]?.enabled&&!accessoryDeployed()&&!probeLocked()){
        enterBranch(current.branches[index].index);
        guideActions++;
      }
    }
    if(action==='exit')rBro.xr.getSession()?.end().catch(()=>{});
    paint();
  }
  const mapButtons=[[],[]],inputRecovery=[global.PulmoXRRecovery.create(),global.PulmoXRRecovery.create()];
  const currentControllerPose=[false,false],currentControllerRay=[false,false];let trackedFloor=false;
  function resetControllerRecovery(){resetTravelGates();uiFocus.forEach(g=>g.reset());for(const gate of inputRecovery)gate.reset();currentControllerPose.fill(false);currentControllerRay.fill(false);scope.velocity=0;}
  function updateControllerRecovery(frame){const space=rBro.xr.getReferenceSpace(),session=rBro.xr.getSession();for(let i=0;i<2;i++){const src=controllerSources[i],present=!!src&&Array.from(session?.inputSources||[]).includes(src);if(!present||src.hand){uiFocus[i].reset();travelGates[i].reset();if(grabSource[i]==='controller'||scopeSteering?.i===i||panelEdit?.i===i)release(i,'controller');inputRecovery[i].reset();currentControllerPose[i]=false;currentControllerRay[i]=false;continue;}let pose=null,rayPose=null;try{pose=frame?.getPose(src.gripSpace||src.targetRaySpace,space);rayPose=frame?.getPose(src.targetRaySpace,space);}catch{}const valid=p=>!!p?.transform&&[p.transform.position.x,p.transform.position.y,p.transform.position.z,p.transform.orientation.x,p.transform.orientation.y,p.transform.orientation.z,p.transform.orientation.w].every(Number.isFinite);const ok=inputRecovery[i].step({id:src,pose:valid(pose)&&valid(rayPose),buttons:Array.from(src.gamepad?.buttons||[]),axes:Array.from(src.gamepad?.axes||[])});currentControllerPose[i]=ok;currentControllerRay[i]=ok;if(!ok){uiFocus[i].reset();travelGates[i].reset();if(grabSource[i]==='controller'||scopeSteering?.i===i||panelEdit?.i===i)release(i,'controller');if(src.handedness==='left'){scope.velocity=0;shaftClutch.reset();clutchAxis=null;clutchHeld=false;probeGrip.reset();}mapButtons[i]=Array.from(src.gamepad?.buttons||[],b=>!!b.pressed);squeezeHeld[i]=!!src.gamepad?.buttons?.[1]?.pressed;}}}

  function toggleSpatialPanel(i){
    if(!active||!viewerValid||benchmark.running()||alignment.running()||procedureTrial.running()||panelEdit?.source==='hand')return false;
    if(worldMenu.visible){
      worldMenu.visible=false;hoverPanels.fill(null);
      grabFeedback='SPATIAL CONTROLS HIDDEN / LEFT Y TO SHOW';
    }else{
      worldMenu.visible=true;
      grabFeedback='SPATIAL CONTROLS READY / AIM AND TRIGGER';
    }
    compactDock.visible=active&&viewerValid&&!worldMenu.visible;
    attempts.panelToggles++;
    haptic(i,.20,36);paint();return true;
  }
  function applyAnalogAnatomy(side,x,y,dt){
    if(benchAligned||spatialCal.snapshot().armed||examCapture.current())return;
    if(mode!=='anatomy'||!placed||!boundsCache||grab.some(Boolean))return;
    const center=pivotMode==='center'?focusWorld():mGrp.position.clone();
    let modified=false;
    if(side==='right'){
      // Right stick: yaw around the visible anatomy centre and move along
      // the viewer's depth axis. It does not move the camera or the user.
      if(Math.abs(x)>.02&&!orientationLocked){
        if(!analogChangedAt)beginViewChange();
        const axes={yaw:new THREE.Vector3(0,1,0),
          pitch:new THREE.Vector3(1,0,0),roll:new THREE.Vector3(0,0,1)};
        mGrp.quaternion.premultiply(
          new THREE.Quaternion().setFromAxisAngle(axes[axisMode],-x*dt*1.35));
        modified=true;
      }
      if(pivotMode==='center')mGrp.position.copy(center).sub(boundsCache.center.clone()
        .multiplyScalar(mGrp.scale.x).applyQuaternion(mGrp.quaternion));
      if(Math.abs(y)>.02){
        if(!analogChangedAt)beginViewChange();
        mGrp.position.addScaledVector(forward,-y*dt*.76);
        modified=true;
      }
    }else if(side==='left'&&Math.abs(y)>.02){
      if(!analogChangedAt)beginViewChange();
      const next=limits.clampScale(mGrp.scale.x*Math.exp(-y*dt*.92),modelExtent());
      mGrp.scale.setScalar(next);
      if(pivotMode==='center')mGrp.position.copy(center).sub(boundsCache.center.clone()
        .multiplyScalar(next).applyQuaternion(mGrp.quaternion));
      modified=true;
    }
    if(modified){
      constrainSizeAndFocus();attempts.thumbstickFrames++;
      analogChangedAt=performance.now();
    }
  }
  function poll(dt){
    const session=rBro.xr.getSession();if(!session)return;
    let leftControllerAvailable=false;
    for(const src of session.inputSources){
      if(!src.gamepad||src.hand)continue;
      // Gamepad commands depend on handedness, not a connected-event slot.
      const mapped=controllerSources.indexOf(src);
      const i=mapped>=0?mapped:src.handedness==='left'?0:src.handedness==='right'?1:-1;
      if(i<0||controllerSources[i]!==src||!currentControllerPose[i])continue;
      // Input-source array slots are connection order, NOT left/right.
      const side=src.handedness||controllerSide[i];
      if(side==='left')leftControllerAvailable=true;
      const buttons=src.gamepad.buttons||[];
      uiFocus[i].update(Boolean(buttons[0]?.pressed),Boolean(buttons[1]?.pressed));
      const edge=idx=>{const pressed=!!buttons[idx]?.pressed,prior=!!mapButtons[i][idx];mapButtons[i][idx]=pressed;return pressed&&!prior};
      // Quest Touch xr-standard: trigger[0], grip[1]. Polling backs up
      // WebXR select/squeeze events, but cannot bypass triangle targeting.
      if(buttons[0]){
        if(edge(0)&&!grab[i]){if(side==='right'&&spatialCal.snapshot().armed){calibrationCaptureAt=performance.now();if(calibrationPose){spatialCal.capture(calibrationPose);grabFeedback=spatialCal.snapshot().state.replaceAll('_',' ');}else grabFeedback='RIGHT CONTROLLER NOT TRACKED / RETRY';paint();}else onTrigger(i);}
        if(!buttons[0].pressed&&grab[i]?.input==='trigger')release(i,'controller','trigger');
      }
      if(spatialCal.snapshot().armed){travelGates[i].reset();continue;}
      if(buttons[1]){
        const pressed=!!buttons[1].pressed;
        if(pressed&&!squeezeHeld[i]&&!grab[i]&&!scopeSteering)
          startGrab(i,'controller','grip');
        if(!pressed&&squeezeHeld[i])release(i,'controller','grip');
        squeezeHeld[i]=pressed;
      }
      const axes=Array.from(src.gamepad.axes||[]);
      const n=axes.length>=4?2:0;
      const ax=Number.isFinite(axes[n])?axes[n]:0,ay=Number.isFinite(axes[n+1])?axes[n+1]:0;
      const fallback=n===2&&Math.abs(ax)<.13&&Math.abs(ay)<.13;
      const x=instrument.inputAxis(fallback?axes[0]:ax),y=instrument.inputAxis(fallback?axes[1]:ay);
      const command4=edge(4),command5=edge(5),selecting=Boolean(buttons[0]?.pressed||buttons[1]?.pressed||uiFocus[i].active());
      if(!selecting&&side==='right'&&command4)setMode(mode==='anatomy'?'procedure':'anatomy');
      if(!selecting&&side==='left'&&command4)frameGroup();
      // Quest left-controller Y: restore/hide the spatial menu. This avoids
      // a permanent HUD and works from either anatomy or bronchoscopy.
      if(!selecting&&side==='left'&&command5)toggleSpatialPanel(i);
      if(!currentControllerPose[i])continue;
      if(mode==='anatomy'){
        if(side==='right'&&edge(3)&&xrPresentation==='vr'){toggleTravel();continue;}
        if(travelMode){
          const command=travelGates[i].step({side,x:axes[n],y:axes[n+1],allowed:workspaceCanMove()&&!buttons[0]?.pressed&&!buttons[1]?.pressed});
          if(command){if(moveWorkspace(command)){travelSteps++;grabFeedback='TRAVEL / '+command.toUpperCase()+' · RELEASE STICK';}else travelBlocked++;paint();}
          continue;
        }
        if(!panelEdit&&!benchmark.running()&&!alignment.running())applyAnalogAnatomy(side,x,y,dt);
        continue;
      }
      if(mode!=='procedure')continue;
      if(handProcedure||!referenceVideoReady()||!procedureInputFacts().controllersReady){scope.velocity=0;scopeSteering=null;continue;}
      if(!trialInputValid()){scope.velocity=0;scopeSteering=null;continue;}
      if(uiFocus.some(g=>g.active())||handMenuBlocked.left||handMenuBlocked.right){scope.velocity=0;continue;}
      if(!patientMotionAllowed()||accessoryDeployed()||probeLocked()||ebusProbe.snapshot().mode==='radial'||panelEdit){scope.velocity=0;continue;}
      if(physicalControl?.snapshot().armed)continue;
      if(side==='left'){
        // Insertion and shaft roll are independent. Neutral stick stops
        // insertion immediately; no unintended scope drift after release.
        scope.velocity=instrument.velocity(y,CFG.scopeSpd,station.snapshot().insertionMultiplier);if(scope.atBranch&&scope.velocity>0)scope.velocity=0;
        scope.roll=instrument.rollStep(scope.roll,x,dt);
      }else if(side==='right'&&!scopeSteering){
        // Tip bending is incremental and holds when the stick returns to
        // centre. The original scope state and lumen gate remain in charge.
        scope.deflH=instrument.tipStep(scope.deflH,x,dt);
        scope.deflV=instrument.tipStep(scope.deflV,-y,dt);
      }
      if(!selecting&&side==='right'&&command5)activate('tool');
    }
    // A vanished controller must not leave the original scope advancing.
    if(mode==='procedure'&&!leftControllerAvailable)scope.velocity=0;
  }
  // World-space architectural VR shell, independent of the anatomical source.
  // Fixed when the session starts: viewer head motion creates genuine parallax
  // and presence. No fake lung geometry, HUD skyboxes or computer-room overlay.
  const room=new THREE.Group();room.visible=false;scene.add(room);
  // Quiet, static vertical luminance gradient for architectural room depth.
  // Vertex colours are one mesh and one draw call; no blur, bloom or sky HDR.
  const chamberGeometry=new THREE.SphereGeometry(8,32,16);
  const heights=chamberGeometry.attributes.position,tones=[];
  const floorTone=new THREE.Color(0x070e14),horizonTone=new THREE.Color(0x182630);
  const ceilingTone=new THREE.Color(0x090f16);
  for(let i=0;i<heights.count;i++){
    const height=heights.getY(i);
    const tone=height<0
      ?floorTone.clone().lerp(horizonTone,Math.min(1,Math.max(0,(height+4)/4)))
      :horizonTone.clone().lerp(ceilingTone,Math.min(1,height/6));
    tones.push(tone.r,tone.g,tone.b);
  }
  chamberGeometry.setAttribute('color',new THREE.Float32BufferAttribute(tones,3));
  const chamber=new THREE.Mesh(chamberGeometry,
    new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.BackSide,
      depthWrite:false,fog:false}));
  chamber.position.y=1.22;
  chamber.renderOrder=-100;room.add(chamber);
  const floor=new THREE.Mesh(new THREE.CircleGeometry(3.8,64),
    new THREE.MeshStandardMaterial({color:0x14242e,roughness:1,metalness:0,
      transparent:true,opacity:1}));
  floor.rotation.x=-Math.PI/2;room.add(floor);
  const grid=new THREE.GridHelper(7.2,20,0x4e6671,0x263843);
  grid.material.transparent=true;grid.material.opacity=.24;
  grid.position.y=.003;room.add(grid);
  const ringMaterial=new THREE.MeshBasicMaterial({
    color:0x51727f,transparent:true,opacity:.19,depthWrite:false});
  const spatialRings=[];
  for(const radius of [1.3,2.3,3.4]){
    const ring=new THREE.Mesh(new THREE.RingGeometry(radius,radius+.006,64),
      ringMaterial);
    ring.rotation.x=-Math.PI/2;ring.position.y=.012;room.add(ring);
    spatialRings.push(ring);
  }
  const patientStation=global.PulmoXRPatient.createVisual(THREE,scene);
  let patientReturn=null,patientZone={allowed:false,state:'INACTIVE'},patientView='external',patientZoneLast=null;
  function patientMotionAllowed(){return !patientData.hostedRodControls&&(!campusActive||(!campusPending&&viewerValid&&global.PulmoReferenceCampus.procedureAllowed(campus.G,campusLocal())))&&(!patientReturn||Boolean(viewerValid&&patientStation.zone(head.toArray()).allowed));}
  function advance(amount){if(!trialInputValid()){scope.velocity=0;return;}if(!patientMotionAllowed()||!referenceVideoReady()){scope.velocity=0;return;}const prior=scope.t,id=scope.segId;const was=scope.atBranch;const r=sourceAdvance(amount);if(scope.motionEvidence?.blocked){if(procedureTrial.running())procedureTrial.blocked();grabFeedback='INSERTION BLOCKED / '+scope.motionEvidence.reason;}if(!was&&scope.atBranch){guideVisible=true;if(xrPresentation==='vr'){guidePlane.visible=false;worldMenu.visible=true;compactDock.visible=false;hoverPanels.fill(null);}else{guidePlane.visible=true;panelPinned.delete(guidePlane);positionPanels();}paint();}if(amount>0){lastAdvanceAt=performance.now();lastAdvanceBlocked=scope.segId===id&&Math.abs(scope.t-prior)<1e-7&&!scope.atBranch;}return r;}
  function retract(amount){if(!trialInputValid()){scope.velocity=0;return;}lastAdvanceAt=-Infinity;lastAdvanceBlocked=false;if(!patientMotionAllowed()){scope.velocity=0;return;}return sourceRetract(amount);}
  function junctionRows(){try{const basis=ctx.getOpticalBasis?.()||global.PulmoXRVideoScope.poseBasis(THREE,pathCurves[scope.segId].getTangent(Math.min(.999,scope.t)),scope.roll,scope.deflH,scope.deflV,CFG.deflMax);return global.PulmoXRJunction.choices({segment:SEG_MAP[scope.segId],segments:SEG_MAP,curves:pathCurves,diameterMm:getScopeDiameterMm(),mmPerUnit:getMmPerSceneUnit(),clearance:global.PulmoXR08.assessLumenClearance,heading:basis.direction.toArray(),field:ctx.getLumenField?.()});}catch{return [];}}
  function confirmAimedBranch(){if(!scope.atBranch||accessoryDeployed()||probeLocked()||physicalControl?.snapshot().armed)return;const r=global.PulmoXRJunction.aimed(junctionRows());if(r)enterBranch(r.index);else{guideVisible=true;if(xrPresentation==='vr'){guidePlane.visible=false;worldMenu.visible=true;compactDock.visible=false;}else{guidePlane.visible=true;positionPanels();}grabFeedback='AIM AMBIGUOUS / SELECT LABELLED BRANCH';paint();}}
  function enterBranch(index){if(!trialInputValid()||!referenceVideoReady())return;if(!patientMotionAllowed()||accessoryDeployed()||probeLocked()||physicalControl?.snapshot().armed)return;const r=junctionRows()[index];if(!scope.atBranch||!r?.available){if(procedureTrial.running())procedureTrial.branch(r?.id,false);scope.velocity=0;grabFeedback='BRANCH BLOCKED / '+(r?.reason||'NO SOURCE');paint();return;}const ok=sourceEnterBranch(index);if(procedureTrial.running())procedureTrial.branch(r.id,Boolean(ok));if(ok){scope.velocity=0;scopeSteering=null;grabFeedback='BRANCH SELECTED / '+r.label+' / ADVANCE TO ENTER';paint();}return ok;}
  function leavePatientStation(){
    if(!patientReturn)return;const old=patientReturn;patientReturn=null;
    mGrp.position.copy(old.position);mGrp.quaternion.copy(old.quaternion);mGrp.scale.copy(old.scale);mGrp.updateMatrixWorld(true);scaleMode=old.scaleMode;
    plinth.visible=old.plinth;patientStation.hide();patientZone={allowed:false,state:'INACTIVE'};patientZoneLast=null;resetEmbodiedGrip();scope.velocity=0;updateScope();
  }
  function enterPatientStation(){
    if(!active||!viewerValid||xrPresentation!=='vr'||mode!=='procedure'||getMeshMode()!=='reference'||accessoryDeployed()||probeLocked()||physicalControl?.snapshot().armed){grabFeedback='REFERENCE VR PROCEDURE / RETRACT AND DISARM FIRST';return false;}
    const root=pathCurves[deviceLab.ancestry(SEG_MAP,scope.segId)[0]],scale=getMmPerSceneUnit()/1000;
    if(!root||!Number.isFinite(scale)||scale<=0||scale>.5){grabFeedback='REFERENCE GEOMETRY UNAVAILABLE';return false;}
    const spec=global.PulmoXRPatient.placement({head:head.toArray(),forward:forward.toArray(),floor:room.position.y});
    if(campusActive){const corners=[[-.38,-1.66,0],[.38,-1.66,0],[-.38,.45,0],[.38,.45,0]].map(v=>global.PulmoXRPatient.toWorld(spec,v).map((x,i)=>x-room.position.toArray()[i]));if(!corners.every(v=>global.PulmoReferenceCampus.procedureAllowed(campus.G,v))){grabFeedback='BED FOOTPRINT OUTSIDE INTERVENTION ROOM / REPOSITION';return false;}}
    if(!global.PulmoXRPatient.operatorZone(spec,head.toArray()).allowed){grabFeedback='STAND OR SIT AT REACHABLE HEAD-END HEIGHT';return false;}
    stopPanelEdit();summonGeneration++;summonTween=null;release(0);release(1);finishViewChange();ctx.setReferenceMotion?.(1);
    patientReturn={position:mGrp.position.clone(),quaternion:mGrp.quaternion.clone(),scale:mGrp.scale.clone(),scaleMode,plinth:plinth.visible};
    patientStation.place(spec);patientView='external';plinth.visible=false;scope.velocity=0;scopeSteering=null;resetEmbodiedGrip();shaftClutch.reset();clutchAxis=null;clutchHeld=false;
    mGrp.quaternion.copy(patientStation.group.quaternion);mGrp.scale.setScalar(scale);mGrp.position.copy(new THREE.Vector3(...spec.neck)).sub(root.getPoint(0).multiplyScalar(scale).applyQuaternion(mGrp.quaternion));mGrp.updateMatrixWorld(true);scaleMode='reference-patient';
    patientZone=patientStation.zone(head.toArray());patientZoneLast=null;updateScope();positionPanels();grabFeedback='REFERENCE PATIENT / AIRWAY ENTRY ALIGNED';return true;
  }
  function updatePatientStation(){
    if(!patientReturn)return;
    if(getMeshMode()!=='reference'||mode!=='procedure'||xrPresentation!=='vr'){leavePatientStation();return;}
    patientStation.group.visible=viewerValid;
    patientZone=viewerValid?patientStation.zone(head.toArray()):{allowed:false,state:'NO_TRACKED_OPERATOR'};
    if(!patientMotionAllowed()){scope.velocity=0;scopeSteering=null;resetEmbodiedGrip(true);shaftClutch.reset();clutchAxis=null;clutchHeld=false;if(physicalControl?.snapshot().armed)physicalControl.stop('OPERATOR_OUTSIDE_REFERENCE_ZONE');}
    if(patientZoneLast!==patientZone.state){patientZoneLast=patientZone.state;grabFeedback=patientZone.allowed?'REFERENCE PATIENT / OPERATOR ZONE':'APPROACH HEAD OF BED / MOTION BLOCKED';paint();}
  }
  const plinth=new THREE.Mesh(new THREE.CylinderGeometry(.72,.78,.055,64),
    new THREE.MeshStandardMaterial({color:0x253742,metalness:0,roughness:1,envMapIntensity:0,
      transparent:true,opacity:.45}));
  plinth.position.set(0,.03,0);room.add(plinth);
  const stage=global.PulmoXRStagePresence.create(THREE,room,{floor,grid,plinth,rings:spatialRings});
  const laboratory=spatialGeometry.createLaboratory(THREE,room);
  const campusRequested=new URLSearchParams(location.search).get('campus')==='1'||new URLSearchParams(location.search).get('hostedXR')==='1';
  const campus=campusRequested&&global.PulmoReferenceCampus?.create(THREE,room);
  let campusActive=false,campusPending=false,campusTransfers=0,campusMorphIndex=0,campusBench=null,campusScienceError=null,campusLastZone=null;
  const campusScience=global.PulmoCampusScience;
  function currentCampusZone(){return campusActive&&!campusPending&&campus.G.valid(campusLocal())?campus.G.zone(campusLocal()):null;}
  function openCampusScience(){const hosted=patientData.hostedCampusControls?.snapshot();if(hosted){const zone=currentCampusZone(),routes=global.PulmoHostedCampus.roomRoutes(hosted,zone);hostedDestination=routes.find(r=>r.id===hosted.routeId)?.id||routes[0]?.id||null;menuPage='hosted-room';actionHitbox=panelLayouts[menuPage];worldMenu.visible=true;compactDock.visible=false;paint();return;}const page=campusScience?.page(currentCampusZone());if(!page){grabFeedback='STATION UNAVAILABLE / RETURN TO REGISTERED FLOOR';paint();return;}menuPage=page;actionHitbox=panelLayouts[page];worldMenu.visible=true;compactDock.visible=false;paint();}
  function hostedRoomSync(reframe=false){const hosted=patientData.hostedCampusControls?.snapshot();if(!campusActive||!hosted)return;const state=global.PulmoHostedCampus.roomState(hosted,currentCampusZone(),patientData.hostedNumericalControls?.snapshot());mGrp.visible=state.ready;if(state.ready&&reframe)frameGroup();campus.updateHosted?.(hosted,patientData.hostedNumericalControls?.snapshot());}
  function campusEquipmentAllowed(zone,id){const state={active:campusActive,tracking:viewerValid,pending:campusPending,mode};const h=patientData.hostedCampusControls?.snapshot();return h?global.PulmoHostedCampus.roomActionAllowed(h,zone,id,state):global.PulmoReferenceCampus.equipmentAllowed(zone,id,state);}
  const campusLocal=()=>head.clone().sub(room.position).toArray();
  function campusOffset(target,yaw=0){
    const ref=rBro.xr.getReferenceSpace(),Ctor=global.XRRigidTransform;
    if(!ref?.getOffsetReferenceSpace||!Ctor)return false;
    const world=target.map((v,i)=>v+room.position.toArray()[i]),o=campus.G.offset(head.toArray(),world,yaw);
    try{rBro.xr.setReferenceSpace(ref.getOffsetReferenceSpace(new Ctor({x:o.x,y:o.y,z:o.z},{x:0,y:Math.sin(yaw/2),z:0,w:Math.cos(yaw/2)})));workspaceRelayout=true;scope.velocity=0;return true;}catch{return false;}
  }
  function campusTransfer(id){
    if(!campusActive||!viewerValid||campusPending||benchAligned||spatialCal.snapshot().armed||accessoryDeployed()||probeLocked()||physicalControl?.snapshot().armed){grabFeedback='RETRACT ACCESSORIES AND DISARM BEFORE STATION TRANSFER';return false;}
    const target=global.PulmoReferenceCampus.transfer(campus.G,campusLocal(),id);if(!target){grabFeedback='STATION TRANSFER UNAVAILABLE / RETURN INSIDE VIRTUAL FLOOR';return false;}
    setMode('anatomy');release(0);release(1);resetControllerRecovery();panelPinned.clear();if(!campusOffset(target,campusScience.transferYaw(forward.toArray(),id))){grabFeedback='STATION TRANSFER UNAVAILABLE';return false;}
    campusPending=true;campusBench=null;campusScienceError=null;campusTransfers++;mGrp.visible=false;worldMenu.visible=false;compactDock.visible=false;return true;
  }
  chamber.visible=false;grid.material.opacity=0;ringMaterial.opacity=0;floor.material.transparent=true;floor.material.opacity=0;
  stage.root.getObjectByName('xr-architectural-datums').visible=false;
  const plinthSkirt=new THREE.Mesh(new THREE.CylinderGeometry(.755,.775,.038,64),new THREE.MeshStandardMaterial({color:0x404a50,metalness:0,roughness:.97,envMapIntensity:0}));plinthSkirt.position.y=-.024;plinthSkirt.name='machined-plinth-skirt';plinth.add(plinthSkirt);
  plinth.material.color.setHex(0x727c80);plinth.material.opacity=1;plinth.material.transparent=false;
  // Surface target from a real per-frame hit test. Not room reconstruction.
  mrReticle=new THREE.Mesh(
    new THREE.RingGeometry(.075,.092,48).rotateX(-Math.PI/2),
    new THREE.MeshBasicMaterial({color:0x8fd6d7,side:THREE.DoubleSide,
      transparent:true,opacity:.94,depthWrite:false}));
  mrReticle.name='xr17b-actual-hit-test-reticle';
  mrReticle.renderOrder=32;mrReticle.visible=false;scene.add(mrReticle);
  // Plinth only indicates working region, never anatomical scale or a patient metric.
  const panelCanvas=document.createElement('canvas');panelCanvas.width=1024;panelCanvas.height=600;
  const panelCtx=panelCanvas.getContext('2d');
  const panelTex=new THREE.CanvasTexture(panelCanvas);
  panelTex.encoding=THREE.sRGBEncoding;
  worldMenu=new THREE.Mesh(new THREE.PlaneGeometry(.82,.48),
    new THREE.MeshBasicMaterial({map:panelTex,transparent:true,side:THREE.DoubleSide,depthWrite:false,depthTest:false}));
  worldMenu.renderOrder=40;worldMenu.visible=false;scene.add(worldMenu);
  const mainSpatialSurface=spatialGeometry.create(THREE,worldMenu,{width:.82,height:.48,radius:1.65,deckStart:.535,texture:panelTex});
  const examDeck=exam.createDeck(THREE,worldMenu);
  const dockCanvas=document.createElement('canvas');dockCanvas.width=1024;dockCanvas.height=180;const dockCtx=dockCanvas.getContext('2d'),dockTex=new THREE.CanvasTexture(dockCanvas);dockTex.encoding=THREE.sRGBEncoding;
  const compactDock=new THREE.Mesh(new THREE.PlaneGeometry(.76,.112),new THREE.MeshBasicMaterial({map:dockTex}));compactDock.name='xr-compact-command-rail';compactDock.visible=false;scene.add(compactDock);
  let railActions=spatialExperience.layoutRail('anatomy');
  const railSurface=spatialGeometry.create(THREE,compactDock,{width:.76,height:.112,radius:1.6,deckStart:0,texture:dockTex,depth:.019});
  railSurface.setActions(railActions);
  // Two focused pages, six generous targets each. The expert controls do
  // not crowd the core anatomy view, and no original command is removed.
  const panelLayouts={
    rod:[{id:'rod-cycle',label:'CYCLE SHAPES',u:.05,v:.54,w:.43,h:.12},{id:'reset',label:'RECENTER',u:.52,v:.54,w:.43,h:.12},{id:'console-reading',label:'RESIZE CONSOLE',u:.05,v:.69,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.69,w:.43,h:.12}],
    primary:[
      {id:'anatomy',label:'ANATOMY',u:.05,v:.54,w:.43,h:.12},
      {id:'procedure',label:'BRONCHOSCOPY',u:.52,v:.54,w:.43,h:.12},
      {id:'reset',label:'RECENTER',u:.05,v:.69,w:.43,h:.12},
      {id:'view',label:'FOCUS VIEW',u:.52,v:.69,w:.43,h:.12},
      {id:'more',label:'EXPERT TOOLS',u:.05,v:.84,w:.43,h:.12},
      {id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}
    ],
    "campus-hub-science":[{"id":"campus-nav","label":"LABORATORY STATIONS","u":0.05,"v":0.54,"w":0.43,"h":0.12},{"id":"workspace-open","label":"VIRTUAL MOVEMENT","u":0.52,"v":0.54,"w":0.43,"h":0.12},{"id":"back","label":"REFERENCE CONTROLS","u":0.05,"v":0.69,"w":0.43,"h":0.12},{"id":"exit","label":"EXIT XR","u":0.52,"v":0.69,"w":0.43,"h":0.12}],
    "campus-anatomy-science":[{"id":"morph-prev","label":"PREVIOUS BRANCH","u":0.05,"v":0.54,"w":0.43,"h":0.12},{"id":"morph-next","label":"NEXT BRANCH","u":0.52,"v":0.54,"w":0.43,"h":0.12},{"id":"inspect","label":"ANATOMY INSPECTION","u":0.05,"v":0.69,"w":0.43,"h":0.12},{"id":"reset","label":"RECENTER ANATOMY","u":0.52,"v":0.69,"w":0.43,"h":0.12},{"id":"back","label":"REFERENCE CONTROLS","u":0.05,"v":0.84,"w":0.43,"h":0.12},{"id":"campus-nav","label":"LABORATORY STATIONS","u":0.52,"v":0.84,"w":0.43,"h":0.12}],
    "campus-physiology-science":[{"id":"physics-reset","label":"RESET R3 REFERENCE","u":0.05,"v":0.54,"w":0.43,"h":0.12},{"id":"back","label":"REFERENCE CONTROLS","u":0.52,"v":0.54,"w":0.43,"h":0.12},{"id":"measured-open","label":"MEASURED RESPIRATION","u":0.05,"v":0.69,"w":0.90,"h":0.12},{"id":"campus-nav","label":"LABORATORY STATIONS","u":0.52,"v":0.84,"w":0.43,"h":0.12}],
    "campus-engineering-science":[{"id":"bench-linear","label":"LINEAR FEM","u":0.05,"v":0.54,"w":0.43,"h":0.12},{"id":"bench-normal","label":"NORMAL CONTACT","u":0.52,"v":0.54,"w":0.43,"h":0.12},{"id":"bench-friction","label":"FRICTION","u":0.05,"v":0.69,"w":0.43,"h":0.12},{"id":"bench-elastica","label":"NONLINEAR ROD","u":0.52,"v":0.69,"w":0.43,"h":0.12},{"id":"bench-channel","label":"CURVED CHANNEL","u":0.05,"v":0.84,"w":0.43,"h":0.12},{"id":"campus-nav","label":"LABORATORY STATIONS","u":0.52,"v":0.84,"w":0.43,"h":0.12}],
    "campus-intervention-science":[{"id":"procedure","label":"ENTER BRONCHOSCOPY","u":0.05,"v":0.54,"w":0.43,"h":0.12},{"id":"back","label":"REFERENCE CONTROLS","u":0.52,"v":0.54,"w":0.43,"h":0.12},{"id":"reset","label":"RECENTER ANATOMY","u":0.05,"v":0.69,"w":0.43,"h":0.12},{"id":"campus-nav","label":"LABORATORY STATIONS","u":0.52,"v":0.84,"w":0.43,"h":0.12}],
    campus:[
      {id:'campus-hub',label:'SCIENTIFIC HUB',u:.05,v:.54,w:.43,h:.12},{id:'campus-anatomy',label:'ANATOMICAL SCIENCES',u:.52,v:.54,w:.43,h:.12},
      {id:'campus-physiology',label:'COMPUTATIONAL PHYSIOLOGY',u:.05,v:.69,w:.43,h:.12},{id:'campus-intervention',label:'INTERVENTIONAL SCIENCES',u:.52,v:.69,w:.43,h:.12},
      {id:'campus-engineering',label:'BIOMEDICAL ENGINEERING',u:.05,v:.84,w:.43,h:.12},{id:'back',label:'BACK',u:.52,v:.84,w:.43,h:.12}
    ],
    advanced:[
      {id:'inspect',label:'ANATOMY INSPECTION',u:.05,v:.54,w:.43,h:.095},
      {id:'scale',label:'SOURCE SCALE',u:.52,v:.54,w:.43,h:.095},
      {id:'guide',label:'PROCEDURE GUIDE',u:.05,v:.65,w:.43,h:.095},
      {id:'precision',label:'VIEW CONTROLS',u:.52,v:.65,w:.43,h:.095},
      {id:'tool',label:'INSTRUMENT',u:.05,v:.76,w:.43,h:.095},
      {id:'airway-map',label:'AIRWAY MAP',u:.52,v:.76,w:.43,h:.095},
      {id:'back',label:'BACK',u:.05,v:.87,w:.43,h:.095},
      {id:'workspace-open',label:'VIRTUAL WORKSPACE',u:.52,v:.87,w:.43,h:.095}
    ],
    workspace:[
      {id:'workspace-left',label:'STEP LEFT',u:.05,v:.54,w:.28,h:.12},
      {id:'workspace-forward',label:'STEP FORWARD',u:.36,v:.54,w:.28,h:.12},
      {id:'workspace-right',label:'STEP RIGHT',u:.67,v:.54,w:.28,h:.12},
      {id:'workspace-turn-left',label:'TURN LEFT 30°',u:.05,v:.69,w:.28,h:.12},
      {id:'workspace-back',label:'STEP BACK',u:.36,v:.69,w:.28,h:.12},
      {id:'workspace-turn-right',label:'TURN RIGHT 30°',u:.67,v:.69,w:.28,h:.12},
      {id:'back-expert',label:'BACK',u:.05,v:.84,w:.28,h:.12},
      {id:'travel-toggle',label:'STICK TRAVEL',u:.36,v:.84,w:.28,h:.12},
      {id:'workspace-options',label:'OPTIONS',u:.67,v:.84,w:.28,h:.12}
    ],
    'workspace-options':[
      {id:'spatial-open',label:'SPATIAL CALIBRATION',u:.05,v:.54,w:.43,h:.095},{id:'panel-shift',label:'SWITCH MENU SIDE',u:.52,v:.54,w:.43,h:.095},
      {id:'panel-edit-open',label:'WINDOW POSITION',u:.05,v:.65,w:.43,h:.095},{id:'research-open',label:'RESEARCH EVIDENCE',u:.52,v:.65,w:.43,h:.095},{id:'body-toggle',label:'BODY',u:.05,v:.76,w:.43,h:.095},{id:'hand-procedure',label:'HAND PROCEDURE',u:.52,v:.76,w:.43,h:.095},
      {id:'workspace-open',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'spatial-viewpoint',label:'JUMP TO VIEWPOINT',u:.52,v:.87,w:.43,h:.095}
    ],
    measured:[{id:'measured-play',label:'PLAY / PAUSE',u:.05,v:.54,w:.43,h:.12},{id:'measured-clear',label:'CLEAR RECORDING',u:.52,v:.54,w:.43,h:.12},{id:'measured-prev',label:'PREVIOUS SECOND',u:.05,v:.69,w:.43,h:.12},{id:'measured-next',label:'NEXT SECOND',u:.52,v:.69,w:.43,h:.12},{id:'measured-back',label:'BACK',u:.05,v:.84,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}],
    research:[{id:'measured-open',label:'MEASURED RESPIRATION',u:.05,v:.54,w:.90,h:.12},{id:'research-clear',label:'CLEAR SNAPSHOT',u:.05,v:.69,w:.43,h:.12},{id:'session-review-open',label:'MOTION REVIEW',u:.52,v:.69,w:.43,h:.12},{id:'workspace-options',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    'panel-edit':[
      {id:'panel-select',label:'SELECT WINDOW',u:.05,v:.54,w:.43,h:.095},{id:'panel-size',label:'RESIZE WINDOW',u:.52,v:.54,w:.43,h:.095},
      {id:'panel-reset',label:'RESET WINDOWS',u:.05,v:.65,w:.43,h:.095},{id:'panel-compose',label:'ARRANGE WORKSPACE',u:.52,v:.65,w:.43,h:.095},{id:'panel-reach',label:'REACH PROFILE',u:.05,v:.76,w:.90,h:.095},{id:'back-expert',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}
    ],
    'hosted-room':[{id:'hosted-room-prev',label:'PREVIOUS RESULT',u:.05,v:.54,w:.43,h:.12},{id:'hosted-room-next',label:'NEXT RESULT',u:.52,v:.54,w:.43,h:.12},{id:'hosted-room-load',label:'LOAD CASE RESULT',u:.05,v:.69,w:.43,h:.12},{id:'hosted-fields',label:'FIELD CONTROLS',u:.52,v:.69,w:.43,h:.12},{id:'campus-nav',label:'LABORATORY STATIONS',u:.05,v:.84,w:.43,h:.12},{id:'workspace-open',label:'VIRTUAL MOVEMENT',u:.52,v:.84,w:.43,h:.12}],
    'hosted-stations':[{id:'hosted-prev',label:'PREVIOUS STATION',u:.05,v:.54,w:.43,h:.12},{id:'hosted-next',label:'NEXT STATION',u:.52,v:.54,w:.43,h:.12},{id:'hosted-transfer',label:'TRANSFER',u:.05,v:.69,w:.43,h:.12},{id:'hosted-fields',label:'FIELD CONTROLS',u:.52,v:.69,w:.43,h:.12},{id:'back-expert',label:'BACK',u:.05,v:.84,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}],
    numerical:[{id:'numerical-field-prev',label:'PREVIOUS FIELD',u:.05,v:.54,w:.43,h:.12},{id:'numerical-field-next',label:'NEXT FIELD',u:.52,v:.54,w:.43,h:.12},{id:'numerical-time-prev',label:'EARLIER SOLVED TIME',u:.05,v:.69,w:.43,h:.12},{id:'numerical-time-next',label:'LATER SOLVED TIME',u:.52,v:.69,w:.43,h:.12},{id:'back-expert',label:'BACK',u:.05,v:.84,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}],
    inspection:[
      {id:'inspect-toggle',label:'INDIVIDUAL STRUCTURES',u:.05,v:.54,w:.43,h:.12},
      {id:'inspect-spread',label:'EXPLODED VIEW',u:.52,v:.54,w:.43,h:.12},
      {id:'inspect-lungs',label:'SEPARATE LUNGS',u:.05,v:.69,w:.43,h:.12},
      {id:'inspect-restore',label:'REASSEMBLE',u:.52,v:.69,w:.43,h:.12},
      {id:'back-expert',label:'BACK',u:.05,v:.84,w:.43,h:.12},
      {id:'inspect-isolate',label:'ISOLATE SELECTED',u:.52,v:.84,w:.43,h:.12}
    ],
    section:[
      {id:'section-toggle',label:'SECTION ON / OFF',u:.05,v:.54,w:.43,h:.095},{id:'section-axis',label:'SECTION AXIS',u:.52,v:.54,w:.43,h:.095},
      {id:'section-prev',label:'SLICE BACK',u:.05,v:.65,w:.43,h:.095},{id:'section-next',label:'SLICE FORWARD',u:.52,v:.65,w:.43,h:.095},
      {id:'section-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}
    ],
    ct:[
      {id:'ct-axis',label:'SELECT PLANE',u:.05,v:.54,w:.43,h:.12},
      {id:'ct-sections',label:'HIDE / SHOW MPR',u:.52,v:.54,w:.43,h:.12},
      {id:'ct-prev',label:'SLICE - 1',u:.05,v:.69,w:.43,h:.12},
      {id:'ct-next',label:'SLICE + 1',u:.52,v:.69,w:.43,h:.12},
      {id:'back-expert',label:'BACK',u:.05,v:.84,w:.43,h:.12},
      {id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}
    ],
    station:[
      {id:'procedure-navigation',label:'NAVIGATION',u:.05,v:.54,w:.43,h:.095},{id:'hand-control-open',label:'INPUT & HANDS',u:.52,v:.54,w:.43,h:.095},
      {id:'scope-setup',label:'SCOPE / OPTICS',u:.05,v:.65,w:.43,h:.095},{id:'patient-open',label:'PATIENT & BED',u:.52,v:.65,w:.43,h:.095},
      {id:'channel-open',label:'WORKING CHANNEL',u:.05,v:.76,w:.43,h:.095},{id:'suite-open',label:'RESEARCH TOOLS',u:.52,v:.76,w:.43,h:.095},
      {id:'anatomy',label:'RETURN TO ANATOMY',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}
    ],
    'procedure-input':[{id:'hand-procedure',label:'INPUT MODE',u:.05,v:.54,w:.43,h:.12},{id:'hand-steering',label:'STEERING',u:.52,v:.54,w:.43,h:.12},{id:'hand-gain',label:'MOTION GAIN',u:.05,v:.69,w:.43,h:.12},{id:'scope-center-tip',label:'CENTER TIP',u:.52,v:.69,w:.43,h:.12},{id:'procedure-home',label:'BACK TO STATION',u:.05,v:.84,w:.90,h:.12}],
    'procedure-navigation':[{id:'scope-forward',label:'ADVANCE STEP',u:.05,v:.54,w:.43,h:.12},{id:'scope-back',label:'WITHDRAW STEP',u:.52,v:.54,w:.43,h:.12},{id:'scope-center-tip',label:'CENTER TIP',u:.05,v:.69,w:.43,h:.12},{id:'station-control',label:'INSERTION CONTROL',u:.52,v:.69,w:.43,h:.12},{id:'procedure-home',label:'BACK',u:.05,v:.84,w:.90,h:.12}],
    'suite-science':[{id:'measured-open',label:'MEASURED RESPIRATION',u:.05,v:.54,w:.43,h:.12},{id:'monitor-focus',label:'MONITOR SIZE',u:.52,v:.54,w:.43,h:.12},{id:'trace-open',label:'INSTRUMENT TRACE',u:.05,v:.69,w:.43,h:.12},{id:'suite-back',label:'PROCEDURE CONTROLS',u:.52,v:.69,w:.43,h:.12},{id:'computed-open',label:'COMPUTED FIELDS',u:.05,v:.84,w:.43,h:.12},{id:'proc-open',label:'PROCEDURE TRIAL',u:.52,v:.84,w:.43,h:.12}],
    'computed-physiology':[{id:'computed-channel',label:'NEXT CHANNEL',u:.05,v:.54,w:.43,h:.12},{id:'computed-clear',label:'CLEAR RESULT',u:.52,v:.54,w:.43,h:.12},{id:'computed-prev',label:'PREVIOUS SAMPLE',u:.05,v:.69,w:.43,h:.12},{id:'computed-next',label:'NEXT SAMPLE',u:.52,v:.69,w:.43,h:.12},{id:'computed-back',label:'SCIENCE CONSOLE',u:.05,v:.84,w:.90,h:.12}],
    'scope-setup':[{id:'scope-profile',label:'SCOPE DIAMETER',u:.05,v:.54,w:.43,h:.095},{id:'station-optics',label:'ENDOSCOPE VIEW',u:.52,v:.54,w:.43,h:.095},{id:'scope-center-tip',label:'CENTER TIP',u:.05,v:.65,w:.43,h:.095},{id:'optical-light',label:'LIGHTING',u:.52,v:.65,w:.43,h:.095},{id:'station-video',label:'VIDEO QUALITY',u:.05,v:.76,w:.43,h:.095},{id:'monitor-focus',label:'MONITOR SIZE',u:.52,v:.76,w:.43,h:.095},{id:'monitor-recenter',label:'RECENTER',u:.05,v:.87,w:.43,h:.095},{id:'scope-setup-back',label:'BACK',u:.52,v:.87,w:.43,h:.095}],
    patient:[{id:'patient-toggle',label:'PATIENT STATION',u:.05,v:.54,w:.43,h:.12},{id:'patient-view',label:'PATIENT VIEW',u:.52,v:.54,w:.43,h:.12},{id:'device-visible',label:'VIRTUAL SCOPE',u:.05,v:.69,w:.43,h:.12},{id:'hand-control-open',label:'HAND CONTROL',u:.52,v:.69,w:.43,h:.12},{id:'patient-back',label:'BACK TO STATION',u:.05,v:.84,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}],
    channel:[
      {id:'channel-cycle',label:'SELECT ACCESSORY',u:.05,v:.54,w:.43,h:.095},
      {id:'channel-action',label:'ACTUATE',u:.52,v:.54,w:.43,h:.095},
      {id:'channel-extend',label:'EXTEND',u:.05,v:.65,w:.43,h:.095},
      {id:'channel-retract',label:'RETRACT',u:.52,v:.65,w:.43,h:.095},
      {id:'optics-toggle',label:'OPTICAL RESPONSE',u:.05,v:.76,w:.43,h:.095},
      {id:'trace-open',label:'INSTRUMENT TRACE',u:.52,v:.76,w:.43,h:.095},
      {id:'channel-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},
      {id:'imaging-open',label:'IMAGING LAB',u:.52,v:.87,w:.43,h:.095}
    ],
    imaging:[
      {id:'radial-toggle',label:'RADIAL VIEW',u:.05,v:.54,w:.43,h:.095},
      {id:'radial-coupling',label:'COUPLING',u:.52,v:.54,w:.43,h:.095},
      {id:'radial-range',label:'RANGE',u:.05,v:.65,w:.43,h:.095},
      {id:'motion-toggle',label:'MOTION UNAVAILABLE',u:.52,v:.65,w:.43,h:.095},
      {id:'regional-toggle',label:'REGIONAL MOTION MAP',u:.05,v:.76,w:.43,h:.095},{id:'ebus-open',label:'EBUS INSTRUMENT',u:.52,v:.76,w:.43,h:.095},
      {id:'imaging-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},
      {id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}
    ],
    ebus:[{id:'radial-toggle',label:'EBUS ON/OFF',u:.05,v:.54,w:.43,h:.095},{id:'ebus-mode',label:'TYPE',u:.52,v:.54,w:.43,h:.095},{id:'ebus-feed',label:'FEED PROBE',u:.05,v:.65,w:.43,h:.095},{id:'ebus-retract',label:'RETRACT PROBE',u:.52,v:.65,w:.43,h:.095},{id:'ebus-roll',label:'ROTATE PROBE',u:.05,v:.76,w:.43,h:.095},{id:'radial-coupling',label:'COUPLING',u:.52,v:.76,w:.43,h:.095},{id:'imaging-open',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    mr:[
      {id:'mr-confirm',label:'PLACE ON SURFACE',u:.05,v:.54,w:.43,h:.12},
      {id:'mr-reposition',label:'REPOSITION',u:.52,v:.54,w:.43,h:.12},
      {id:'mr-preview',label:'FLOATING PREVIEW',u:.05,v:.69,w:.43,h:.12},
      {id:'spatial-open',label:'SPATIAL CALIBRATION',u:.52,v:.69,w:.43,h:.12},
      {id:'back',label:'BACK',u:.05,v:.84,w:.43,h:.12},
      {id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}
    ],
    'spatial-cal':[{id:'spatial-pivot',label:'POINTER PIVOT',u:.05,v:.54,w:.43,h:.095},{id:'spatial-jig',label:'JIG LANDMARKS',u:.52,v:.54,w:.43,h:.095},{id:'spatial-capture',label:'ARM CAPTURE',u:.05,v:.65,w:.43,h:.095},{id:'spatial-align',label:'ALIGN REFERENCE',u:.52,v:.65,w:.43,h:.095},{id:'spatial-proxy',label:'TRACKED POINTER',u:.05,v:.76,w:.43,h:.095},{id:'spatial-planes',label:'PLANE MASK',u:.52,v:.76,w:.43,h:.095},{id:'spatial-clear',label:'CLEAR / UNLOCK',u:.05,v:.87,w:.43,h:.095},{id:'spatial-back',label:'BACK',u:.52,v:.87,w:.43,h:.095}],
    trace:[
      {id:'trace-play',label:'PLAY TRACE',u:.05,v:.54,w:.43,h:.095},
      {id:'trace-pause',label:'PAUSE',u:.52,v:.54,w:.43,h:.095},
      {id:'trace-prev',label:'PREV SAMPLE',u:.05,v:.65,w:.43,h:.095},
      {id:'trace-next',label:'NEXT SAMPLE',u:.52,v:.65,w:.43,h:.095},
      {id:'tool-proxy',label:'TRACKED TOOL PROXY',u:.05,v:.76,w:.43,h:.095},
      {id:'trace-clear',label:'CLEAR TRACE',u:.52,v:.76,w:.43,h:.095},
      {id:'trace-back',label:'BACK TO STATION',u:.05,v:.87,w:.43,h:.095},
      {id:'haptic-open',label:'HAPTIC LAB',u:.52,v:.87,w:.43,h:.095}
    ],
    'haptic-lab':[{id:'haptic-cue',label:'CONTACT CUES',u:.05,v:.54,w:.43,h:.12},{id:'haptic-arm',label:'ARM LOCAL DRY RUN',u:.52,v:.54,w:.43,h:.12},{id:'haptic-stop',label:'STOP DRY RUN',u:.05,v:.69,w:.43,h:.12},{id:'haptic-back',label:'BACK TO TRACE',u:.52,v:.69,w:.43,h:.12},{id:'session-review-open',label:'MOTION REVIEW',u:.05,v:.84,w:.43,h:.12},{id:'exit',label:'EXIT XR',u:.52,v:.84,w:.43,h:.12}],
    'session-review':[{id:'record-start',label:'START RECORDING',u:.05,v:.54,w:.43,h:.095},{id:'record-stop',label:'STOP / REVIEW',u:.52,v:.54,w:.43,h:.095},{id:'review-prev',label:'PREVIOUS SECOND',u:.05,v:.65,w:.43,h:.095},{id:'review-next',label:'NEXT SECOND',u:.52,v:.65,w:.43,h:.095},{id:'review-play',label:'PLAY / PAUSE',u:.05,v:.76,w:.43,h:.095},{id:'record-share',label:'LOCAL OBSERVER',u:.52,v:.76,w:.43,h:.095},{id:'review-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'record-clear',label:'CLEAR RECORDING',u:.52,v:.87,w:.43,h:.095}],
    precision:[
      {id:'undo',label:'UNDO',u:.05,v:.54,w:.43,h:.095},
      {id:'redo',label:'REDO',u:.52,v:.54,w:.43,h:.095},
      {id:'pivot',label:'PIVOT CENTER',u:.05,v:.65,w:.43,h:.095},
      {id:'axis',label:'AXIS YAW',u:.52,v:.65,w:.43,h:.095},
      {id:'hand-transform',label:'HANDS FREE',u:.05,v:.76,w:.43,h:.095},
      {id:'hand-axis',label:'HAND AXIS FREE',u:.52,v:.76,w:.43,h:.095},
      {id:'back-expert',label:'BACK',u:.05,v:.87,w:.43,h:.095},
      {id:'hand-control-open',label:'HAND CONTROL',u:.52,v:.87,w:.43,h:.095}
    ],
    'hand-control':[{id:'hand-gain',label:'MOTION GAIN',u:.05,v:.54,w:.43,h:.095},{id:'hand-steering',label:'THUMB / WRIST',u:.52,v:.54,w:.43,h:.095},{id:'hand-procedure',label:'HAND PROCEDURE',u:.05,v:.65,w:.43,h:.095},{id:'exam-open',label:'EXAMINATION TOOLS',u:.52,v:.65,w:.43,h:.095},{id:'bench-open',label:'SELECTION TASK',u:.05,v:.76,w:.43,h:.095},{id:'align-open',label:'ALIGNMENT TASK',u:.52,v:.76,w:.43,h:.095},{id:'hand-control-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    'hmi-procedure':[{id:'proc-start',label:'START TRIAL',u:.05,v:.54,w:.43,h:.095},{id:'proc-mark',label:'MARK TARGET',u:.52,v:.54,w:.43,h:.095},{id:'proc-submit',label:'SUBMIT RETURN',u:.05,v:.65,w:.43,h:.095},{id:'proc-cancel',label:'CANCEL TRIAL',u:.52,v:.65,w:.43,h:.095},{id:'hmi-review',label:'RESEARCH REVIEW',u:.05,v:.76,w:.90,h:.095},{id:'suite-open',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    'hmi-review':[{id:'effort-down',label:'EFFORT −',u:.05,v:.54,w:.43,h:.095},{id:'effort-up',label:'EFFORT +',u:.52,v:.54,w:.43,h:.095},{id:'effort-save',label:'SAVE EFFORT',u:.05,v:.65,w:.90,h:.095},{id:'hmi-review-back',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    'hmi-alignment':[{id:'align-gain',label:'HAND GAIN',u:.05,v:.54,w:.43,h:.095},{id:'align-start',label:'START TRIAL',u:.52,v:.54,w:.43,h:.095},{id:'align-submit',label:'SUBMIT ALIGNMENT',u:.05,v:.69,w:.43,h:.095},{id:'align-cancel',label:'CANCEL TRIAL',u:.52,v:.69,w:.43,h:.095},{id:'hmi-review',label:'RESEARCH REVIEW',u:.05,v:.76,w:.90,h:.095},{id:'hand-control-open',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    'hmi-benchmark':[{id:'bench-target-A',label:'A',u:.05,v:.54,w:.43,h:.095},{id:'bench-target-B',label:'B',u:.52,v:.54,w:.43,h:.095},{id:'bench-target-C',label:'C',u:.05,v:.65,w:.43,h:.095},{id:'bench-target-D',label:'D',u:.52,v:.65,w:.43,h:.095},{id:'bench-start',label:'START TRIAL',u:.05,v:.76,w:.43,h:.095},{id:'bench-cancel',label:'CANCEL TRIAL',u:.52,v:.76,w:.43,h:.095},{id:'hand-control-open',label:'BACK',u:.05,v:.87,w:.43,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095}],
    exam:[{id:'caliper-arm',label:'ARM CALIPER',u:.05,v:.54,w:.43,h:.12},{id:'caliper-clear',label:'CLEAR LANDMARKS',u:.52,v:.54,w:.43,h:.12},{id:'section-open',label:'SECTION TOOLS',u:.05,v:.69,w:.43,h:.12},{id:'exam-equipment',label:'TANGIBLE CONTROLS',u:.52,v:.69,w:.43,h:.12},{id:'hand-control-open',label:'BACK',u:.05,v:.84,w:.90,h:.12}],
    'exam-equipment':[{id:'section-toggle',label:'SECTION ON / OFF',u:.05,v:.54,w:.43,h:.12},{id:'section-axis',label:'SECTION AXIS',u:.52,v:.54,w:.43,h:.12},{id:'section-prev',label:'SLICE BACK',u:.05,v:.69,w:.43,h:.12},{id:'section-next',label:'SLICE FORWARD',u:.52,v:.69,w:.43,h:.12},{id:'exam-open',label:'BACK',u:.05,v:.84,w:.90,h:.12}]
  };
  for(const actions of Object.values(panelLayouts))actions.push({id:'console-reading',label:'Read',u:.68,v:.018,w:.14,h:.066},{id:'console-collapse',label:'Minimize',u:.83,v:.018,w:.14,h:.066});
  actionHitbox=panelLayouts.primary;
  function nextPatientView(view){return view==='external'?'transparent':'external';}
  function branchPageVisible(atBranch,setup,running){return atBranch&&(running||!setup);}
  function clinicalBranchActions(rows,running){const out=rows.slice(0,3).map((r,i)=>({id:'guide-branch'+i,label:r.label||'Branch '+(i+1),branchAvailable:r.available===true,u:.05+(i%2)*.47,v:.54+Math.floor(i/2)*.11,w:.43,h:.095}));out.push(running?{id:'proc-cancel',label:'CANCEL TRIAL',u:.05,v:.87,w:.90,h:.095}:{id:'scope-back',label:'WITHDRAW STEP',u:.05,v:.87,w:.43,h:.095});if(!running)out.push({id:'branch-settings',label:'INPUT & HANDS',u:.05,v:.76,w:.90,h:.095},{id:'exit',label:'EXIT XR',u:.52,v:.87,w:.43,h:.095});return out;}
  function paint(){
    if(!scope.atBranch)clinicalBranchSetup=false;const clinicalBranch=mode==='procedure'&&xrPresentation==='vr'&&branchPageVisible(scope.atBranch,clinicalBranchSetup,procedureTrial.running());if(mode==='procedure'&&xrPresentation==='vr')actionHitbox=clinicalBranch?clinicalBranchActions(junctionRows(),procedureTrial.running()):panelLayouts[menuPage];
    const c=panelCtx,w=1024,h=600;delete controlTypography.console;
    const audit=getPatientAudit?.();
    const role=getMeshMode();
    const referenceFocus=role==='reference'?(getReferenceFocus?.()||null):null;
    const rod=patientData.hostedRodControls?.snapshot(),numerical=patientData.hostedNumericalControls?.snapshot(),hosted=patientData.hostedCampusControls?.snapshot();if(hosted&&!hosted.routes.some(x=>x.id===hostedDestination))hostedDestination=hosted.routeId;
    const source=rod?'STATIONARY CENTRELINE / NO ANATOMICAL CONTACT':numerical?'VERIFIED NUMERICAL SAMPLES / NO ANATOMICAL OVERLAY':role==='patient'&&getCTStudy?.()
      ?'VERIFIED NIFTI SOURCE / RAS-COFRAMED · ANATOMY UNVALIDATED'
      :role==='patient'&&audit?.status==='coframed'
      ?(audit.source==='synthetic'?'SYNTHETIC · COFRAMED ONLY':'CT-DERIVED · COFRAMED / UNVERIFIED')
      :'PROCEDURAL REFERENCE · UNCALIBRATED';
    const clearance=mode==='procedure'?clearanceState():null;
    spatialUI.frame(c,w,h);
    const pageTitle=clinicalBranch?'Choose airway branch':menuPage==='procedure-navigation'?'Airway navigation':menuPage==='procedure-input'?'Hand and instrument input':rod?'Instrument mechanics research':menuPage==='session-review'?'Reference motion review':menuPage==='haptic-lab'?'Instrument contact laboratory':menuPage==='spatial-cal'?'Spatial bench calibration':menuPage==='patient'?'Reference patient station':menuPage==='ebus'?'EBUS instrument research':menuPage==='research'?'Source research evidence':menuPage==='mr'?'Mixed reality placement':
      menuPage==='suite-science'?'Integrated scientific console':menuPage==='computed-physiology'?'Computed network fields':menuPage==='measured'?'Measured respiratory physiology':menuPage==='trace'?'Physical instrument trace':
      menuPage==='station'?'Bronchoscopy workstation':menuPage==='scope-setup'?'Reference scope and optics':
      menuPage==='channel'?'Working channel':
      menuPage==='imaging'?'Imaging laboratory':
      menuPage.endsWith('-science')?'Scientific station / '+(currentCampusZone()||'unavailable'):menuPage==='campus'?'Transfer within current VR session':menuPage==='workspace'||menuPage==='workspace-options'?'Virtual workspace':
      menuPage==='section'?'Reference lobe section':
      menuPage==='hmi-procedure'?'Reference bronchoscopy experiment':menuPage==='hmi-review'?'Local interaction research review':menuPage==='hmi-alignment'?'Rigid-body alignment laboratory':menuPage==='hmi-benchmark'?'Quantitative selection laboratory':menuPage==='panel-edit'?'Independent window placement':
      menuPage==='hosted-room'?'Room scientific evidence':menuPage==='hosted-stations'?'Case scientific stations':
      menuPage==='numerical'?'Numerical field laboratory':
      menuPage==='inspection'?'Anatomical disassembly':
      menuPage==='exam-equipment'?'Tangible examination controls':menuPage==='exam'?'Scientific examination':menuPage==='hand-control'?'Natural hand controls':menuPage==='precision'?'Precision anatomy controls':
      menuPage==='advanced'?'Research instruments':
      menuPage==='ct'?'Source CT / spatial sections':
      mode==='procedure'?'Bronchoscopy':'Anatomical exploration';
    spatialUI.header(c,w,'PulmoSIMU  /  '+(xrPresentation==='ar'?'Mixed reality':'Spatial laboratory'),pageTitle);
    spatialUI.text(c,(menuPage==='panel-edit'?(mode==='procedure'?'FIXED PROCEDURE LANES / SIZE PRESETS OR RESET':'PINCH UPPER LEFT HEADER OR HOLD CONTROLLER GRIP'):menuPage==='trace'?
      (replay.snapshot().loaded?
        'READ-ONLY RECORD · '+replay.snapshot().reviewIndex+' / '+(replay.snapshot().total-1):
        'NO BENCH TRACE · LOAD FROM DESKTOP FIRST')
      :menuPage==='channel'?channel.snapshot().label+' / '+channel.snapshot().extensionMm+' MM'
      :mode==='procedure'
      ?('SEG '+scope.segId+' · '+(SEG_MAP[scope.segId]?.name||'—'))
      :menuPage==='ct'&&ctSpatial
        ?'CT '+ctAxis.toUpperCase()+' / slice '+ctSpatial.snapshot().sections[ctAxis]
        :inspectMode?'INSPECTION · '+(lobes.find(l=>l.id===selectedLobe)?.name||'GRAB A STRUCTURE'):'Original anatomical scene · '+scaleMode+' scale'+(referenceFocus?' · '+referenceFocus:'' )),42,159,w-84,{size:28,min:23,weight:500});
    spatialUI.text(c,spatialUI.label(menuPage==='trace'
       ?'PHYSICAL MEASUREMENT REVIEW · NEVER DRIVES THE ORIGINAL SCOPE'
       :mode==='procedure'
       ?(menuPage==='channel'?'AT JUNCTION: TRIGGERS SELECT BRANCH · USE ACTUATE FOR TOOL':'L GRIP: FEED SHAFT · L STICK: INSERT/ROLL · R GRIP: STEER')
       :xrPresentation==='ar'&&!placed
         ?'MR: SCAN SURFACE · TRIGGER TO PLACE · MENU: OPTIONS'
         :travelMode?'TRAVEL · L STICK STEP / R STICK TURN · R CLICK TO EXIT':'GRAB / STICKS: ANATOMY · R CLICK: TRAVEL · L Y: MENU'),42,200,w-84,{size:25,min:22,color:spatialUI.C.muted});
    spatialUI.text(c,spatialUI.label(menuPage==='trace'
      ?('TRACE QA '+replay.snapshot().engineeringStatus+' / '+
        (replay.snapshot().observation?.tracking?'TRACKING OK':'TRACKING NOT VERIFIED'))
      :xrPresentation==='ar'?
      'MR '+mrPlacement.snapshot().state.toUpperCase()+' / '+
      mrPlacement.snapshot().anchorStatus.toUpperCase()+' · UNVERIFIED ROOM DEPTH'
      :source),42,235,w-84,{size:23,min:20,color:spatialUI.C.fine});
    const clinicalLabel=mode==='procedure'
      ?(clearance
        ?'EST. LUMEN '+clearance.diameterMm.toFixed(1)+' mm  /  TOOL '+clearance.scopeDiameterMm.toFixed(1)+' mm  ·  '+(clearance.canAdvance?'PASS':'BLOCK')
        :'NO VALID LUMEN-TOOL CLEARANCE MODEL')
      :(role==='reference'&&physicsSnapshot
       ?'R3 REFERENCE (ASSUMED)  ·  '+(physicsSnapshot.pressurePa/98.0665).toFixed(1)+
          ' cmH2O  ·  '+(physicsSnapshot.flowM3PerS*1000).toFixed(2)+' L/s'
       :role==='reference'
        ?'R3 REDUCED-ORDER RESEARCH · LOADING / UNAVAILABLE'
        :'CT SOURCE SCALE IS METADATA-DERIVED, NOT CLINICALLY VERIFIED');
    const traceObs=replay.snapshot().observation;
    spatialUI.text(c,spatialUI.label(menuPage==='trace'&&traceObs
      ?'MEAS INS '+traceObs.measured.insertionMm.toFixed(1)+' mm · ERR '+
        traceObs.residual.insertionMm.toFixed(1)+' mm · TIP H '+traceObs.measured.tipHDeg.toFixed(1)+'°'
      :menuPage==='trace'
        ?'NO IMPORTED EXTERNAL REFERENCE RECORD · SOURCE SCOPE UNCHANGED'
        :clinicalLabel),42,272,w-84,{size:24,min:21,color:spatialUI.C.muted});
    spatialUI.text(c,spatialUI.label(active?grabFeedback:'Reference engine ready'),42,305,w-84,{size:23,min:20,color:/BLOCK|FAIL|UNAVAILABLE|INTERFERENCE/.test(grabFeedback)?spatialUI.C.warn:spatialUI.C.accent});
    if(rod){c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,rod.mode+' / '+rod.nodes+' nodes · '+rod.active+' active bounds',42,165,w-84,{size:26,min:18});spatialUI.text(c,'Displacement '+rod.maximumDisplacementMM.toPrecision(4)+' mm · remaining bound '+rod.minimumRemainingBoundMM.toPrecision(3)+' mm',42,203,w-84,{size:23,min:17});spatialUI.text(c,'Elastic energy '+(rod.initialEnergyJ*1e6).toPrecision(4)+' → '+(rod.totalEnergyJ*1e6).toPrecision(4)+' µJ · residual '+rod.residual.toExponential(2),42,244,w-84,{size:22,min:16});spatialUI.text(c,'AMBER: REFERENCE / CYAN: STATIONARY / RED: ACTIVE MATH BOUND',42,295,w-84,{size:19,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage.startsWith('campus-')&&menuPage.endsWith('-science')){
      const zone=currentCampusZone(),expected=menuPage.slice(7,-8);let rows=[],heading='REFERENCE ONLY / NO PATIENT DATA';
      try{if(zone!==expected)throw Error('Return to the selected station');
      if(zone==='anatomy'){const q=campusScience.morphometry(SEGS,pathCurves,getMmPerSceneUnit(),campusMorphIndex);heading=q.name+' / generation '+q.generation;rows=['Centreline length '+q.lengthMm.toFixed(2)+' mm','Nominal diameter '+q.proximalDiameterMm.toFixed(2)+' → '+q.distalDiameterMm.toFixed(2)+' mm','Children '+q.children+' · authored source scale'];}
      else if(zone==='physiology'){const q=campusScience.physiology(physicsSnapshot);heading='R3 ASSUMED LINEAR RC NETWORK';rows=q?['Time '+q.timeS.toFixed(2)+' s · pressure '+q.pressurePa.toFixed(2)+' Pa','Flow '+q.flowLs.toFixed(3)+' L/s · net volume '+q.volumeMl.toFixed(2)+' mL','Conservation residual '+q.residualLs.toExponential(2)+' L/s · NOT CFD']:['Model unavailable'];}
      else if(zone==='engineering'){heading=campusBench?'MANUFACTURED BENCHMARK / '+campusBench.kind.toUpperCase():'SELECT A MANUFACTURED BENCHMARK';rows=campusBench?campusBench.rows.map(([a,b])=>a+' · '+b):['Existing numerical solvers','No measured instrument properties','No coefficients transferred to procedure'];}
      else if(zone==='intervention'){heading='TRACHEAL-ENTRY REFERENCE PROCEDURE';rows=['Existing HD endoscopy and reference shaft','Upper airway not reconstructed','No calibrated tissue forces or patient prediction'];}
      else rows=['Five connected virtual spaces','Use station transfers or bounded travel','Authenticated case review remains separate'];
      if(campusScienceError)rows=[campusScienceError];
      }catch(e){heading='STATION UNAVAILABLE';rows=[String(e.message||e)];}
      c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,heading,42,166,w-84,{size:26,min:18,color:spatialUI.C.accent});rows.slice(0,3).forEach((v,i)=>spatialUI.text(c,v,42,205+i*42,w-84,{size:23,min:17}));c.restore();
    }
    if(menuPage==='session-review'){const s=localRecording.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,s.reason.replaceAll('_',' ')+' · '+s.sampleCount+' samples',42,166,490,{size:23,min:17});spatialUI.text(c,localShareCode?'LOCAL OBSERVER '+localShareCode:'LOCAL RECORDING / NO AUTO UPLOAD',42,204,490,{size:19,min:15});spatialUI.text(c,reviewPacket?'Replay '+(reviewPacket.samples[reviewIndex].t_ms/1000).toFixed(1)+' s · '+(reviewIndex+1)+'/'+reviewPacket.samples.length:'Stop recording or import from session tools',42,245,490,{size:19,min:15});spatialUI.text(c,'READ-ONLY / REFERENCE MOTION',42,287,490,{size:18,min:14,color:spatialUI.C.warn});if(reviewPacket&&reviewCanvas)c.drawImage(reviewCanvas,535,149,440,164);c.restore();}
    if(menuPage==='haptic-lab'){const live=sensorObserver.snapshot(performance.now()),dry=hapticDryRun.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,'GEOMETRY · '+hapticEvidence.state.replaceAll('_',' '),42,165,w-84,{size:24,min:18});spatialUI.text(c,'Margin '+(hapticEvidence.marginMm===null?'—':hapticEvidence.marginMm.toFixed(2)+' mm')+' · Index '+(hapticEvidence.risk===null?'—':hapticEvidence.risk.toFixed(2)),42,205,w-84,{size:22,min:17});spatialUI.text(c,live.state.replaceAll('_',' ')+' / Load '+(live.reportedAxialForceN===null?'—':live.reportedAxialForceN.toFixed(2)+' N (device reported)'),42,245,w-84,{size:19,min:15,color:spatialUI.C.muted});spatialUI.text(c,dry.reason.replaceAll('_',' ')+' · NO PHYSICAL OUTPUT',42,288,w-84,{size:19,min:15,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='spatial-cal'){const s=spatialCal.snapshot(),oc=planeMask.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);const instruction=s.kind==='pivot'?'FIX POINTER TIP / CAPTURE 5 DIFFERENT ORIENTATIONS':s.kind==='jig'?['TOUCH ORIGIN','TOUCH +X 200 mm','TOUCH +Z 150 mm','TOUCH OPPOSITE CORNER'][s.captured]:'START POINTER PIVOT OR JIG LANDMARKS';spatialUI.text(c,instruction,42,165,w-84,{size:23,min:17});spatialUI.text(c,s.state.replaceAll('_',' ')+' · '+s.captured+' samples',42,205,w-84,{size:21,min:17});spatialUI.text(c,'Pointer check '+(s.pointerHoldoutMm===null?'—':s.pointerHoldoutMm.toFixed(1)+' mm')+' / Jig check '+(s.jigHoldoutMm===null?'—':s.jigHoldoutMm.toFixed(1)+' mm'),42,244,w-84,{size:20,min:17,color:spatialUI.C.muted});spatialUI.text(c,(benchAligned?'MANUAL JIG ALIGNED':'NOT REGISTERED')+' · '+oc.state.replaceAll('_',' '),42,287,w-84,{size:19,min:15,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='patient'){c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,patientReturn?'SUPINE MANIKIN · '+patientView.toUpperCase():'ACTIVATE TO PLACE A REFERENCE PATIENT',42,165,w-84,{size:25,min:19});spatialUI.text(c,patientReturn?patientZone.state.replaceAll('_',' '):'Existing source anatomy remains unchanged',42,205,w-84,{size:22,min:18});spatialUI.text(c,'HEAD-END OPERATOR ZONE · TRACHEAL ENTRY ONLY',42,246,w-84,{size:19,min:15,color:spatialUI.C.muted});spatialUI.text(c,'REFERENCE CONTEXT ONLY · NO PATIENT REGISTRATION',42,288,w-84,{size:19,min:15,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='ebus'){const p=ebusProbe.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,'REFERENCE / '+p.mode.toUpperCase()+' · '+p.extensionMm.toFixed(1)+' mm extension',42,165,w-84,{size:25,min:19});spatialUI.text(c,p.status.replaceAll('_',' ')+' · '+(p.shaftLocked?'SCOPE LOCKED':'SCOPE NOT LOCKED'),42,205,w-84,{size:22,min:18});spatialUI.text(c,'LEFT GRIP OR PINCH PROBE AT CHANNEL PORT · FEED/RETRACT',42,245,w-84,{size:19,min:15,color:spatialUI.C.muted});spatialUI.text(c,'IDEAL INTERFACE ONLY · NO TISSUE ULTRASOUND',42,288,w-84,{size:19,min:15,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='research'){
      c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);
      const q=researchSnapshot,b=replay.snapshot();
      const width=q?.frame?610:w-84;
      spatialUI.text(c,q?'UNREVIEWED SOURCE SNAPSHOT · '+q.route_sha256.slice(0,10):'LOAD XR REVIEW SNAPSHOT IN DESKTOP SESSION TOOLS',42,163,width,{size:23,min:18,color:spatialUI.C.accent});
      spatialUI.text(c,q?('Route '+q.route.length_mm.toFixed(1)+' mm · tool '+q.route.diameter_mm.toFixed(1)+' mm · '+q.route.node_count+' nodes'):'No source evidence loaded',42,198,width,{size:23,min:18});
      spatialUI.text(c,q?.mechanics?('L sampled overlap '+q.mechanics.overlap_mm.toFixed(2)+' mm · phase '+q.mechanics.phase):'No current mechanics evidence',42,232,width,{size:22,min:18,color:spatialUI.C.muted});
      spatialUI.text(c,'Independent bench: '+(b.loaded?b.engineeringStatus:'NOT LOADED'),42,266,width,{size:21,min:17,color:spatialUI.C.muted});
      spatialUI.text(c,'NO PATIENT REGISTRATION OR INSTRUMENT COUPLING',42,301,width,{size:19,min:15,color:spatialUI.C.warn});
      if(researchCanvas){c.drawImage(researchCanvas,750,149,220,165);}
      c.restore();
    }
    if(menuPage==='hosted-room'&&hosted){const zone=currentCampusZone(),state=global.PulmoHostedCampus.roomState(hosted,zone,numerical),destination=global.PulmoHostedCampus.roomRoutes(hosted,zone).find(r=>r.id===hostedDestination);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,'Case '+hosted.caseId.slice(0,8)+' / '+String(zone||'outside floor').toUpperCase(),42,166,w-84,{size:25,min:17});spatialUI.text(c,'Selected: '+(destination?.label||'No case result'),42,208,w-84,{size:25,min:17});spatialUI.text(c,state.rows[0],42,257,w-84,{size:22,min:16,color:spatialUI.C.accent});spatialUI.text(c,'RESEARCH ONLY / NO ANATOMICAL OVERLAY OR CASE PROCEDURE',42,299,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='hosted-stations'&&hosted){const current=hosted.routes.find(x=>x.id===hosted.routeId),destination=hosted.routes.find(x=>x.id===hostedDestination);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,'Case '+hosted.caseId.slice(0,8)+' · '+(current?.label||'Source'),42,166,w-84,{size:25,min:18});spatialUI.text(c,'Destination: '+(destination?.station||'')+' / '+(destination?.label||''),42,208,w-84,{size:25,min:17});spatialUI.text(c,hosted.pending?'VERIFYING AUTHORIZED ARTIFACTS…':'SEPARATE ANATOMY AND NUMERICAL VIEWS',42,257,w-84,{size:22,min:16,color:spatialUI.C.accent});spatialUI.text(c,'NO CASE-LINKED PROCEDURE OR REGISTERED OVERLAY',42,299,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='numerical'&&numerical){const f=numerical;c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,f.quantity+' · '+f.sampleCount+' computed samples',42,165,w-84,{size:26,min:18});spatialUI.text(c,f.timeCount>1?'Solved t = '+f.time_s+' s · '+(f.timeIndex+1)+'/'+f.timeCount+' retained ('+f.solvedCount+' solved)':f.time_s===null?'Static field · no time history':'Final solved t = '+f.time_s+' s',42,201,w-84,{size:22,min:16});const g=c.createLinearGradient(42,0,w-42,0);['#1f47cc','#21c4d9','#f0d42e','#d9291f'].forEach((v,i)=>g.addColorStop(i/3,v));c.fillStyle=g;c.fillRect(42,218,w-84,18);spatialUI.text(c,'Color scale '+f.range[0].toPrecision(5)+' — '+f.range[1].toPrecision(5)+' '+f.unit,42,254,w-84,{size:25,min:18});if(f.sampleStatistics)spatialUI.text(c,'Sample range '+f.sampleStatistics.range.map(x=>x.toPrecision(4)).join(' — ')+' · median '+f.sampleStatistics.median.toPrecision(4)+' '+f.unit,42,279,w-84,{size:20,min:15});spatialUI.text(c,'SAMPLES ONLY · NO INTERPOLATION OR ANATOMY OVERLAY',42,305,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='suite-science'){
      const q=campusScience?.physiology(physicsSnapshot),m=measuredReplay.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);
      spatialUI.text(c,'ONE OPERATING SUITE · REFERENCE PROCEDURE RETAINED',42,165,w-84,{size:23,min:17,color:spatialUI.C.accent});
      spatialUI.text(c,q?'Assumed R3 · flow '+q.flowLs.toFixed(3)+' L/s · pressure '+q.pressurePa.toFixed(2)+' Pa':'Assumed R3 reference unavailable',42,204,w-84,{size:23,min:17});
      spatialUI.text(c,m.loaded?'Measured recording · '+m.total+' samples ready for replay':'Measured recording · import CSV in desktop Session tools',42,246,w-84,{size:22,min:16});
      spatialUI.text(c,'SEPARATE MEASURED AND COMPUTED VALUES · NO COUPLING',42,298,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();
    }
    if(menuPage==='computed-physiology'){
      const s=computedReview.snapshot();c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);
      spatialUI.text(c,s.loaded?(s.quantity==='pressure_Pa'?'NODE PRESSURE · ':'BRANCH FLOW · ')+s.id+' · '+s.value.toPrecision(5)+' '+s.unit:'IMPORT COMPUTED REVIEW JSON IN SESSION TOOLS',42,164,w-84,{size:25,min:18});
      if(s.loaded){spatialUI.text(c,'Solved t = '+s.timeS.toFixed(3)+' s · '+(s.timeIndex+1)+'/'+s.retained+' retained / '+s.solved+' solved',42,194,w-84,{size:22,min:16});const d=computedReview.series(),lo=s.range[0],hi=s.range[1],span=Math.max(hi-lo,1e-20),x=i=>42+(w-84)*d.times[i]/d.times.at(-1),y=i=>281-62*(d.values[i]-lo)/span;c.fillStyle='#83b9df';for(let i=0;i<d.times.length;i++){c.fillRect(x(i)-1,y(i)-1,3,3);}c.strokeStyle='#e7ba91';c.beginPath();c.moveTo(x(s.timeIndex),214);c.lineTo(x(s.timeIndex),284);c.stroke();}
      spatialUI.text(c,'COMPUTED SAMPLES ONLY · LOCAL FILE · NO REGISTERED OVERLAY',42,304,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();
    }
    if(menuPage==='hmi-procedure'){const b=procedureTrial.current(),e=b?trialEndpoint():null,last=procedureTrial.snapshot().results.at(-1);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,b?b.phase==='outbound'?'LEFT MAIN BRONCHUS / TARGET PARAMETER 0.35':'WITHDRAW TO TRACHEAL ENTRY':last?'LAST TRIAL / '+last.reason.toUpperCase():'ENTRY / CENTER TIP / EMPTY CHANNEL',42,170,w-84,{size:25,min:17,color:spatialUI.C.accent});spatialUI.text(c,b?'Segment '+scope.segId+' / '+(scope.t*100).toFixed(1)+'% PARAM · '+(e?e.positionErrorMm.toFixed(1)+' mm error':'target not reached'):last?'Elapsed '+(last.elapsedMs/1000).toFixed(1)+' s / '+last.source:'Select hand or controller mode before starting',42,220,w-84,{size:22,min:16});spatialUI.text(c,'REFERENCE GEOMETRY ONLY / NO COMPETENCY OR FORCE CLAIM',42,285,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='hmi-review'){const q=researchSummary(),last=procedureTrial.snapshot().results.at(-1);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,q.groups.length+' CONDITIONS / '+q.groups.reduce((n,g)=>n+g.completed,0)+' COMPLETED TRIALS',42,169,w-84,{size:25,min:17,color:spatialUI.C.accent});spatialUI.text(c,last?.completed?'Last procedure effort: '+(procedureEffort??last.effortRating??'not rated')+' / 10 (0 none · 10 maximal)':'Optional effort rating after completed procedure',42,219,w-84,{size:21,min:15});spatialUI.text(c,'LOCAL SESSION REPORT / DESCRIPTIVE ONLY / NOT A VALIDATED SCALE',42,285,w-84,{size:17,min:13,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='hmi-alignment'){const b=alignment.current(),e=b?alignmentErrors():null,last=alignment.snapshot().results.at(-1);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,b?'ALIGN THE SOLID BLOCK TO THE CYAN OUTLINE':'PINCH BLOCK OR HOLD CONTROLLER GRIP NEAR IT',42,170,w-84,{size:23,min:17,color:spatialUI.C.accent});spatialUI.text(c,b?'Error '+e.positionMm.toFixed(1)+' mm / '+e.orientationDeg.toFixed(1)+'° · '+b.gain+'X':last?'Last: '+last.reason+' / '+(last.positionErrorMm??'—')+' mm / '+(last.orientationErrorDeg??'—')+'°':'Fixed 80 mm offset / 20° yaw · controller 1X',42,220,w-84,{size:22,min:16});spatialUI.text(c,'VIRTUAL ERROR ONLY / TARGET 5 mm AND 5° / RELEASE TO SUBMIT',42,285,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='hmi-benchmark'){const b=benchmark.current(),last=benchmark.snapshot().results.at(-1);c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,b?'SELECT TARGET '+b.target+' / '+b.correct+' OF 8':'START WITH YOUR CHOSEN INPUT METHOD',42,170,w-84,{size:29,min:20,color:spatialUI.C.accent});spatialUI.text(c,b?('Wrong target '+b.wrong+' · Other input '+b.otherInput+' · Interruptions '+b.interruptions):last?('Last: '+last.source+' / '+last.correct+' of 8 / '+(last.elapsedMs/1000).toFixed(2)+' s'):'Same eight targets per trial · local report only',42,230,w-84,{size:22,min:16});spatialUI.text(c,'TECHNICAL SELECTION TASK / NOT CLINICAL VALIDATION',42,285,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();}
    if(menuPage==='exam'||menuPage==='exam-equipment'){c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);if(menuPage==='exam'){const d=caliperDistance();spatialUI.text(c,d?'SURFACE CHORD · '+d.value.toFixed(2)+' '+d.unit:caliperArmed?'ARMED · PINCH TWO POINTS ON SAME MESH':'ARM CALIPER IN ASSEMBLED ANATOMY',42,175,w-84,{size:25,min:18});spatialUI.text(c,'NOT AIRWAY DIAMETER · NO CLINICAL ACCURACY CLAIM',42,245,w-84,{size:21,min:16,color:spatialUI.C.warn});}else{spatialUI.text(c,section?'SECTION '+Math.round(sectionFraction*100)+'%':'SECTION OFF',42,167,460,{size:23,min:17});spatialUI.text(c,'HAND GAIN '+handGain+'X',555,167,425,{size:23,min:17});spatialUI.text(c,'PINCH HANDLE OR DIAL RIM · RELEASE TO CLUTCH',42,300,w-84,{size:21,min:16,color:spatialUI.C.muted});}c.restore();}
    if(menuPage==='measured'){
      const m=measuredReplay.snapshot(),f=v=>Number.isFinite(v)?v.toFixed(3):'—';
      c.save();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);
      spatialUI.text(c,m.loaded?('ORIGINAL CSV · '+m.elapsedS.toFixed(2)+' / '+m.durationS.toFixed(2)+' s · '+(m.index+1)+'/'+m.total):'LOAD ORIGINAL CSV IN SESSION TOOLS BEFORE XR',42,164,w-84,{size:24,min:18});
      const v=m.values;
      spatialUI.text(c,v?'Flow '+f(v.flow)+' L/s · recorded volume '+f(v.volume)+' L · Venturi '+f(v.pressure)+' cmH2O':m.gap?'RECORDING GAP / NO VALUES':'No measured values',42,195,w-84,{size:22,min:16});
      spatialUI.text(c,v?'Chest '+f(v.chest)+' mm · abdomen '+f(v.abd)+' mm':'No anatomical displacement inferred',42,224,w-84,{size:22,min:16});
      const hist=measuredReplay.history();if(hist.length>1){let peak=.001;for(const x of hist)if(Number.isFinite(x.flowLS))peak=Math.max(peak,Math.abs(x.flowLS));const t0=Math.max(0,m.elapsedS-5),d=Math.max(.001,m.elapsedS-t0);c.strokeStyle='#344752';c.beginPath();c.moveTo(42,266);c.lineTo(w-42,266);c.stroke();c.strokeStyle='#83b9df';c.lineWidth=2;c.beginPath();let drawing=false;for(const x of hist){if(x.flowLS===null){drawing=false;continue;}const px=42+(w-84)*(x.timeS-t0)/d,py=266-25*x.flowLS/peak;if(!drawing||x.breakBefore)c.moveTo(px,py);else c.lineTo(px,py);drawing=true;}c.stroke();}
      spatialUI.text(c,'LOCAL SOURCE REPLAY · NO SOLVER OR ANATOMY COUPLING',42,304,w-84,{size:18,min:14,color:spatialUI.C.warn});c.restore();
    }
    if(mode==='procedure'&&xrPresentation==='vr'&&(menuPage==='station'||menuPage==='procedure-navigation'||menuPage==='procedure-input'||clinicalBranch)){const f=procedureInputFacts();c.fillStyle='#101b23';c.fillRect(35,142,w-70,175);spatialUI.text(c,clinicalBranch?'Select a source branch / withdraw to return':menuPage==='procedure-input'?(handSteeringMode==='wrist'?'Pinch right handle / wrist steer':'Right grasp / thumb lever'):(SEG_MAP[scope.segId]?.name||'Reference airway'),42,172,w-84,{size:30,min:21,color:spatialUI.C.accent});spatialUI.text(c,'INPUT '+procedureInputPreference.toUpperCase()+' / '+(handProcedure?'HANDS':'CONTROLLERS')+' · '+(handProcedure?(f.handsReady?'2 HANDS READY':'L '+(f.leftReady?'READY':'OPEN')+' / R '+(f.rightReady?'READY':'OPEN')):(f.controllersReady?'READY':'AWAITING INPUT')),42,226,w-84,{size:22,min:16});spatialUI.text(c,menuPage==='procedure-input'?'LEFT PINCH SHAFT TO FEED / RELEASE TO REGRIP':referenceVideoReady()?'SOURCE VIDEO READY / REFERENCE SIMULATION':'VIDEO NOT FRESH / INSERTION PAUSED',42,285,w-84,{size:20,min:15,color:spatialUI.C.warn});}
    spatialUI.line(c,42,318,w-84);
    for(const a of actionHitbox){
      const x=a.u*w,y=a.v*h,width=a.w*w,height=a.h*h;
      const selected=a.id===mode||(a.id==='scale'&&scaleMode==='source-derived')||(a.id==='travel-toggle'&&travelMode);
      const hovered=hoverPanels.includes(a.id);
      const roomRoutes=hosted?global.PulmoHostedCampus.roomRoutes(hosted,currentCampusZone()):[];const available=(a.branchAvailable!==false) && (!a.id.startsWith('guide-branch')||referenceVideoReady()&&!accessoryDeployed()&&!probeLocked()&&!physicalControl?.snapshot().armed) && (!a.id.startsWith('hosted-room-')||Boolean(roomRoutes.length&&(a.id!=='hosted-room-load'||hostedDestination!==hosted.routeId))) && (a.id!=='hosted-fields'||!campusActive||Boolean(hosted&&global.PulmoHostedCampus.roomState(hosted,currentCampusZone(),numerical).ready)) && (!a.id.startsWith('hosted-')||Boolean(hosted&&!hosted.pending&&(a.id!=='hosted-fields'||numerical)&&(a.id!=='hosted-transfer'||hostedDestination!==hosted.routeId))) && (!a.id.startsWith('numerical-')||Boolean(numerical&&(!a.id.startsWith('numerical-time')||numerical.timeCount>1))) && (a.id!=='scale'||Boolean((audit?.sourceScaleEligible||getCTStudy?.())&&role==='patient')) &&
        (a.id!=='proc-start'||!procedureTrial.running()) && (a.id!=='proc-mark'||procedureTrial.current()?.phase==='outbound'&&scope.segId===1) && (a.id!=='proc-submit'||procedureTrial.current()?.phase==='return'&&scope.segId===0&&scope.t<=.03) && (a.id!=='proc-cancel'||procedureTrial.running()) && (!procedureTrial.running()||['proc-mark','proc-submit','proc-cancel','exit','guide-branch0','guide-branch1','guide-branch2'].includes(a.id)) && (!a.id.startsWith('effort-')||Boolean(procedureTrial.snapshot().results.at(-1)?.completed)) && (a.id!=='align-open'||mode==='anatomy'&&xrPresentation==='vr'&&!section&&!caliperArmed&&!benchAligned&&!patientData.hostedCampusControls&&!patientData.hostedRodControls&&!patientData.hostedNumericalControls) && (!['align-submit','align-cancel'].includes(a.id)||alignment.running()) && (a.id!=='align-submit'||Boolean(alignment.current()?.grips&&!alignmentGrip)) && (!alignment.running()||['align-submit','align-cancel','exit'].includes(a.id)) && (a.id!=='bench-open'||mode==='anatomy'&&xrPresentation==='vr') && (a.id!=='bench-start'||!benchmark.running()) && (a.id!=='bench-cancel'||benchmark.running()) && (!a.id.startsWith('bench-target-')||benchmark.running()) && (!benchmark.running()||a.id.startsWith('bench-target-')||a.id==='bench-cancel'||a.id==='exit') && (a.id!=='panel-reach'||mode==='anatomy'&&xrPresentation==='vr'&&!benchAligned&&!spatialCal.snapshot().armed) && (a.id!=='exam-open'||mode==='anatomy') && (a.id!=='caliper-arm'||mode==='anatomy'&&!inspectMode&&!section&&!benchAligned) && (a.id!=='section-toggle'||menuPage!=='exam-equipment'||Boolean(section||inspectMode&&selectedLobe)) &&
        (a.id!=='undo'||viewHistory.status().undo>0) &&
        (a.id!=='redo'||viewHistory.status().redo>0) &&
        (!a.id.startsWith('trace-')||a.id==='trace-open'||a.id==='trace-back'||replay.snapshot().loaded) &&
        (!a.id.startsWith('measured-')||a.id==='measured-open'||a.id==='measured-back'||measuredReplay.snapshot().loaded) &&
        (!a.id.startsWith('computed-')||a.id==='computed-open'||a.id==='computed-back'||computedReview.snapshot().loaded) &&
        (a.id!=='procedure'||role==='reference') && (a.id!=='inspect-lungs'||role==='reference'||Boolean(patientData.fieldOverlay)) && (a.id!=='travel-toggle'||travelMode||workspaceCanMove());
      a.disabled=!available;
      const settings=station.snapshot();
      const label=a.id==='align-gain'?'HAND GAIN / '+alignmentGain+'X':a.id==='panel-reach'?'REACH / '+reachProfile.toUpperCase():a.id==='inspect'&&hosted?'SCIENTIFIC STATIONS':a.id==='inspect'&&numerical?'NUMERICAL FIELDS':a.id==='anatomy'&&campusActive&&mode==='anatomy'&&menuPage==='primary'?'ROOM SCIENTIFIC CONSOLE':a.id==='view'&&campusActive?'LABORATORY STATIONS':a.id==='travel-toggle'?(travelMode?'TRAVEL ON':'TRAVEL OFF'):a.id==='console-reading'?(readingMode?'Normal':'Enlarge'):a.id==='console-collapse'?'Minimize':a.id==='trace-play'&&(replay.snapshot().playing)?'PLAYING TRACE':
        a.id==='record-share'?(localShare?'STOP LOCAL OBSERVER':'LOCAL OBSERVER'):a.id==='review-play'?(reviewPlaying?'PAUSE REVIEW':'PLAY REVIEW'):a.id==='haptic-cue'?(cueEngine.snapshot().enabled?'CONTACT CUES ON':'CONTACT CUES OFF'):a.id==='spatial-proxy'?(showPassiveProxy?'POINTER ON':'POINTER OFF'):a.id==='spatial-planes'?(planeMaskEnabled?'PLANE MASK ON':'PLANE MASK OFF'):a.id==='patient-toggle'?(patientReturn?'LEAVE PATIENT':'ENTER PATIENT STATION'):a.id==='patient-view'?'VIEW '+patientView.toUpperCase():a.id==='body-toggle'?(bodyEnabled?'BODY ON':'BODY OFF'):a.id==='hand-procedure'?('INPUT / '+procedureInputPreference.toUpperCase()):
        a.id==='ebus-mode'?'TYPE '+ebusProbe.snapshot().mode.toUpperCase():a.id==='radial-toggle'?(radialEnabled?'EBUS ON':'EBUS OFF'):
        a.id==='radial-coupling'?(radialCoupling==='air'?'AIR':'IDEAL FLUID'):
        a.id==='radial-range'?'RANGE '+radialRange+' MM':
        a.id==='motion-toggle'?'MOTION UNAVAILABLE':
        a.id==='optics-toggle'?(!depthOpticsAvailable?'RAW SOURCE ONLY':opticsEnabled?'OPTICS ON':'OPTICS OFF'):
        a.id==='channel-action'?(channel.snapshot().tool==='suction'?(channel.snapshot().suction?'STOP INDICATOR':'SUCTION INDICATOR'):channel.snapshot().jawsOpen?'CLOSE JAWS':'ACTUATE'):
        a.id==='device-visible'?(deviceVisible?'HIDE VIRTUAL SCOPE':'SHOW VIRTUAL SCOPE'):
        a.id==='airway-map'?(routeVisible?'HIDE AIRWAY MAP':'SHOW AIRWAY MAP'):
        a.id==='optical-light'?'LIGHT '+opticalModes[opticalIndex].name:
        a.id==='guide'&&mode==='anatomy'?'LOBE SECTION':
        a.id==='panel-select'?'WINDOW '+panelTarget.toUpperCase():
        a.id==='regional-toggle'?(regionalDisplay?'REGIONAL MAP ON':'REGIONAL MAP OFF'):
        a.id==='section-toggle'?(section?'SECTION OFF':'SECTION ON'):
        a.id==='section-axis'?'AXIS '+sectionAxis.toUpperCase():
        a.id==='inspect-lungs'&&role!=='reference'?(patientData.fieldOverlay?.visible()?'HIDE FIELD':'SHOW FIELD'):
        a.id==='inspect-isolate'?(inspectionFilter==='isolate'?'SHOW ALL STRUCTURES':'ISOLATE SELECTED'):
        a.id==='inspect-toggle'?(inspectMode?'WHOLE ORGAN':'INDIVIDUAL STRUCTURES'):
        a.id==='display-path'?'DISPLAY PATH':
        a.id==='station-layout'?'LAYOUT '+settings.pose.label:
        a.id==='station-video'?'VIDEO '+settings.capture.label:
        a.id==='scope-profile'?'SCOPE '+getScopeDiameterMm().toFixed(1)+' MM':
        a.id==='station-optics'?'VIEW '+settings.fovDegrees+' DEG':
        a.id==='procedure-home'&&clinicalBranchSetup?'RETURN TO BRANCHES':a.id==='station-control'?(settings.control==='fine'?'FINE INSERTION':'STANDARD INSERTION'):
        a.id==='scale'&&role==='patient'&&getCTStudy?.()?'CT SECTIONS':
        a.id==='hand-gain'?'GAIN '+handGain+'X':a.id==='hand-steering'?(handSteeringMode==='wrist'?'PINCH / WRIST':'GRASP / LEVER'):a.id==='hand-transform'?'HANDS '+handTransformMode.toUpperCase():a.id==='hand-axis'?'HAND AXIS '+handAxis.toUpperCase():
        a.id==='axis'&&orientationLocked?'ORIENTATION LOCKED':
        a.id==='ct-axis'?'PLANE '+ctAxis.toUpperCase():
        a.id==='ct-sections'&&ctSpatial?(ctSpatial.snapshot().visible?'HIDE MPR':'SHOW MPR'):
        a.id==='view'
        ?(mode==='procedure'?'PROCEDURE STATION':
          xrPresentation==='ar'?'MR PLACEMENT':
          stage.snapshot().mode==='studio'?'FOCUS VIEW':'STUDIO VIEW'):
        a.id==='pivot'?(pivotMode==='center'?'PIVOT CENTER':'PIVOT ORIGIN'):
        a.id==='axis'?'AXIS '+axisMode.toUpperCase():a.label;
      recordControl('console',spatialUI.control(c,{x,y,w:width,h:height,title:label,hovered,selected,available,action:a.id,physical:true}));
    }
    mainSpatialSurface.setActions(actionHitbox);mainSpatialSurface.update(hoverPanels);
    railActions=mode==='procedure'&&xrPresentation==='vr'?[{id:'dock-open',label:'OPEN CONTROLS',u:.02,v:.10,w:.96,h:.80}]:spatialExperience.layoutRail(mode);
    for(const a of railActions)a.disabled=a.id==='dock-mode'&&mode==='anatomy'&&role!=='reference';
    uiPaintCache.paint('rail',[mode,role,guideVisible,hoverPanels.filter(id=>railActions.some(a=>a.id===id))],()=>{delete controlTypography.rail;dockCtx.clearRect(0,0,1024,180);for(const a of railActions){const title=a.id==='dock-mode'?(mode==='anatomy'?'Bronchoscopy':'Anatomy'):a.id==='dock-guide'?(guideVisible?'Hide guide':'Guide'):a.label;recordControl('rail',spatialUI.control(dockCtx,{x:a.u*1024,y:a.v*180,w:a.w*1024,h:a.h*180,title,hovered:hoverPanels.includes(a.id),available:!a.disabled,action:a.id,physical:true}));}dockTex.needsUpdate=true;});
    railSurface.setActions(railActions);railSurface.update(hoverPanels);
    panelTex.needsUpdate=true;
    paintMonitorControls();paintEBUSControls();paintGuide();
  }
  // Live bronchoscopy is rendered from the ORIGINAL camScope directly
  // into a render target owned by the SAME VR WebGL context. No canvas
  // readback, second-context upload, video recording or synthetic camera.
  const scopeTarget=new THREE.WebGLRenderTarget(
    station.snapshot().capture.width,station.snapshot().capture.height,{
    minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter,
    format:THREE.RGBAFormat,depthBuffer:true,stencilBuffer:false
  });
  scopeTexture=scopeTarget.texture;scopeTexture.encoding=THREE.sRGBEncoding;
  const depthOpticsAvailable=rBro.capabilities.isWebGL2;
  if(depthOpticsAvailable){scopeTarget.depthTexture=new THREE.DepthTexture(scopeTarget.width,scopeTarget.height,THREE.UnsignedIntType);}
  const opticalResponse=depthOpticsAvailable?deviceLab.opticalMaterial(THREE,scopeTarget):null;
  let monitorStatus='not-started',monitorError=null,monitorFrames=0;
  let monitorFailures=0,monitorRecoveries=0,monitorRetryAt=0;
  let monitorBudget=instrument.videoCadenceGovernor(),videoIntervalFloor=0;
  const liveVideo=global.PulmoXRLiveVideo.create();let videoClock=0,videoChromeAt=-Infinity,lastVideoFresh=false;
  const monitorRoot=new THREE.Group();
  const endoscopyTower=global.PulmoXRProcedureTower.create(THREE,scene),ultrasoundTower=global.PulmoXRProcedureTower.create(THREE,scene,{secondary:true});
  monitorRoot.name='xr16-independent-endoscopy-display';
  const monitorFrame=new THREE.Mesh(new THREE.PlaneGeometry(1.00,.665),
    new THREE.MeshBasicMaterial({color:0x171b1e,side:THREE.DoubleSide}));
  monitorFrame.position.z=-.012;monitorRoot.add(monitorFrame);
  const monitorHousing=spatialGeometry.monitorHousing(THREE,monitorRoot);
  const monitorControlsCanvas=document.createElement('canvas');monitorControlsCanvas.width=1024;monitorControlsCanvas.height=128;const monitorControlsCtx=monitorControlsCanvas.getContext('2d'),monitorControlsTex=new THREE.CanvasTexture(monitorControlsCanvas);monitorControlsTex.encoding=THREE.sRGBEncoding;
  const monitorToolbar=new THREE.Mesh(new THREE.PlaneGeometry(.70,.078),new THREE.MeshBasicMaterial({map:monitorControlsTex}));monitorToolbar.name='endoscope-independent-control-shelf';monitorToolbar.position.set(0,-.395,.005);monitorRoot.add(monitorToolbar);
  const monitorActions=[{id:'monitor-console',label:'Console',u:.015,v:.10,w:.30,h:.80},{id:'monitor-quality',label:'Quality',u:.35,v:.10,w:.30,h:.80},{id:'monitor-recenter',label:'Recenter',u:.685,v:.10,w:.30,h:.80}];
  const monitorControlSurface=spatialGeometry.create(THREE,monitorToolbar,{width:.70,height:.078,radius:2.5,deckStart:0,depth:.017,texture:monitorControlsTex});
  function paintMonitorControls(){
    const titles=monitorActions.map(a=>a.id==='monitor-console'?(worldMenu.visible?'Hide controls':'Controls'):a.id==='monitor-focus'?(monitorFocus?'Restore':'Focus'):a.id==='monitor-guide'?(guideVisible?'Hide guide':'Guide'):a.id==='monitor-quality'?station.snapshot().capture.label:a.id==='monitor-station'?'Setup':a.label);
    uiPaintCache.paint('monitor-controls',[titles,hoverPanels.filter(id=>monitorActions.some(a=>a.id===id))],()=>{delete controlTypography.monitorControls;monitorControlsCtx.clearRect(0,0,1024,128);monitorActions.forEach((a,i)=>recordControl('monitorControls',spatialUI.control(monitorControlsCtx,{x:a.u*1024,y:a.v*128,w:a.w*1024,h:a.h*128,title:titles[i],hovered:hoverPanels.includes(a.id),available:true,action:a.id,physical:true})));monitorControlsTex.needsUpdate=true;});
    monitorControlSurface.setActions(monitorActions);monitorControlSurface.update(hoverPanels);
  }
  // Keep anatomical source pixels clear: identification and instrument data
  // are physically above/below the image, never drawn across the lumen.
  const rawMonitorMaterial=new THREE.MeshBasicMaterial({map:scopeTexture,side:THREE.DoubleSide,depthTest:false,depthWrite:false,toneMapped:false});
  const monitorImage=new THREE.Mesh(new THREE.PlaneGeometry(.94,.529),
    opticalResponse?.material||rawMonitorMaterial);
  monitorImage.position.y=-.012;
  rawMonitorMaterial.depthTest=true;rawMonitorMaterial.depthWrite=true;if(opticalResponse){opticalResponse.material.depthTest=true;opticalResponse.material.depthWrite=true;}
  monitorImage.visible=false;monitorImage.renderOrder=30;monitorRoot.add(monitorImage);
  const radialCanvas=document.createElement('canvas');radialCanvas.width=512;radialCanvas.height=512;
  const radialTexture=new THREE.CanvasTexture(radialCanvas);radialTexture.encoding=THREE.sRGBEncoding;
  const ebusScreen=new THREE.Group();ebusScreen.name='ui09-independent-ebus-display';ebusScreen.visible=false;scene.add(ebusScreen);
  const ebusFrame=new THREE.Mesh(new THREE.PlaneGeometry(.64,.69),new THREE.MeshBasicMaterial({color:0x171b1e,side:THREE.DoubleSide}));ebusFrame.position.z=-.012;ebusScreen.add(ebusFrame);
  const ebusHousing=spatialGeometry.monitorHousing(THREE,ebusScreen,{width:.64,height:.69,depth:.052});
  const radialPanel=new THREE.Mesh(new THREE.PlaneGeometry(.57,.57),new THREE.MeshBasicMaterial({map:radialTexture,side:THREE.DoubleSide,depthTest:true,depthWrite:true,toneMapped:false}));
  radialPanel.position.set(0,-.006,.003);radialPanel.renderOrder=31;radialPanel.visible=false;ebusScreen.add(radialPanel);
  const ebusStatusCanvas=document.createElement('canvas');ebusStatusCanvas.width=1024;ebusStatusCanvas.height=76;
  const ebusStatusCtx=ebusStatusCanvas.getContext('2d'),ebusStatusTexture=new THREE.CanvasTexture(ebusStatusCanvas);ebusStatusTexture.encoding=THREE.sRGBEncoding;
  const ebusStatusMesh=new THREE.Mesh(new THREE.PlaneGeometry(.60,.044),new THREE.MeshBasicMaterial({map:ebusStatusTexture,toneMapped:false}));ebusStatusMesh.position.set(0,.313,.005);ebusScreen.add(ebusStatusMesh);
  const ebusControlCanvas=document.createElement('canvas');ebusControlCanvas.width=1024;ebusControlCanvas.height=150;
  const ebusControlCtx=ebusControlCanvas.getContext('2d'),ebusControlTexture=new THREE.CanvasTexture(ebusControlCanvas);ebusControlTexture.encoding=THREE.sRGBEncoding;
  const ebusToolbar=new THREE.Mesh(new THREE.PlaneGeometry(.61,.078),new THREE.MeshBasicMaterial({map:ebusControlTexture}));ebusToolbar.position.set(0,-.393,.005);ebusScreen.add(ebusToolbar);
  const ebusActions=[{id:'ebus-feed',label:'Feed',u:.018,v:.10,w:.232,h:.80},{id:'ebus-retract',label:'Retract',u:.264,v:.10,w:.232,h:.80},{id:'ebus-roll',label:'Rotate',u:.510,v:.10,w:.232,h:.80},{id:'radial-range',label:'Range',u:.756,v:.10,w:.226,h:.80}];
  const ebusControlSurface=spatialGeometry.create(THREE,ebusToolbar,{width:.61,height:.078,radius:2.5,deckStart:0,depth:.017,texture:ebusControlTexture});
  function paintEBUSControls(){const p=ebusProbe.snapshot(),c=ebusControlCtx;
    for(const a of ebusActions)a.disabled=p.mode==='off'||a.id!=='radial-range'&&p.mode!=='radial'||a.id==='ebus-feed'&&p.extensionMm>=12||a.id==='ebus-retract'&&p.extensionMm<=0;
    uiPaintCache.paint('ebus-controls',[radialRange,ebusActions.map(a=>a.disabled),hoverPanels.filter(id=>ebusActions.some(a=>a.id===id))],()=>{delete controlTypography.ebusControls;c.clearRect(0,0,1024,150);for(const a of ebusActions){const title=a.id==='radial-range'?radialRange+' mm':a.label;recordControl('ebusControls',spatialUI.control(c,{x:a.u*1024,y:a.v*150,w:a.w*1024,h:a.h*150,title,hovered:hoverPanels.includes(a.id),available:!a.disabled,action:a.id,physical:true}));}ebusControlTexture.needsUpdate=true;});
    ebusControlSurface.setActions(ebusActions);ebusControlSurface.update(hoverPanels);
  }
  function paintEBUSStatus(){const p=ebusProbe.snapshot(),c=ebusStatusCtx;
    uiPaintCache.paint('ebus-status',[p.mode,p.extensionMm.toFixed(1),radialRange],()=>{c.fillStyle=spatialUI.C.surface;c.fillRect(0,0,1024,76);spatialUI.text(c,p.mode.toUpperCase()+' EBUS / REFERENCE',18,48,670,{size:35,min:27,weight:550});spatialUI.text(c,p.mode==='radial'?p.extensionMm.toFixed(1)+' mm':radialRange+' mm',1005,48,300,{size:32,min:25,align:'right',color:spatialUI.C.accent});ebusStatusTexture.needsUpdate=true;});
    ebusHousing.setStatus(!radialEvidence||['SCAN_UNAVAILABLE','ORIGIN_OUTSIDE_LUMEN','PROBE_STOWED','CLEARANCE_BLOCKED'].includes(radialEvidence.state)?'unavailable':'live');
  }
  function updateProcedureTowers(){const enabled=active&&viewerValid&&mode==='procedure'&&xrPresentation==='vr';const args={enabled,floor:room.position.y,room:room.position.toArray(),head:(procedureAnchor?.head||head).toArray(),patient:patientStation.snapshot().placement};endoscopyTower.update({...args,screen:scopeScreen,halfHeight:.344,lowerExtension:.10});ultrasoundTower.update({...args,screen:ebusScreen,halfHeight:.35,lowerExtension:.09});}
  function updateEBUSAssembly(){
    if(mode!=='procedure'||getMeshMode()!=='reference'||!viewerValid){ebusVisual.hide();return;}
    const frame=ctx.getReferenceMotionFrame?.()||mGrp;frame.updateWorldMatrix(true,false);const rootCurve=pathCurves[deviceLab.ancestry(SEG_MAP,scope.segId)[0]],entry=rootCurve?.getPoint(0).applyMatrix4(frame.matrixWorld),entryDirection=rootCurve?.getTangent(0).transformDirection(frame.matrixWorld),p=ebusProbe.snapshot(),b=probeBasis(p.mode==='radial'?p.extensionMm:0),tipWorld=scope.pos.clone().applyMatrix4(frame.matrixWorld),probeWorld=new THREE.Vector3(...b.origin).applyMatrix4(frame.matrixWorld),worldPerMm=frame.getWorldScale(new THREE.Vector3()).x/(getMmPerSceneUnit()*(ctx.getReferenceMotionFactor?.()||1));
    ebusVisual.update({handle:videoScope.group,entry,entryDirection,tipWorld,probeWorld,probeForward:new THREE.Vector3(...b.forward).transformDirection(frame.matrixWorld),probeUp:new THREE.Vector3(...b.up).transformDirection(frame.matrixWorld),worldPerMm,diameterMm:getScopeDiameterMm(),mode:p.mode,extensionMm:p.extensionMm,showConnection:videoScope.group.visible,mouth:patientReturn?patientStation.mouthWorld():null,showEntryGuide:patientView!=='external'});
  }
  function updateRadial(now){
    const show=mode==='procedure'&&getMeshMode()==='reference'&&radialEnabled;
    ebusScreen.visible=show;radialPanel.visible=show;monitorImage.scale.setScalar(1);monitorImage.position.x=0;
    if(!show){ultrasoundTower.hide();return;}
    if(now-radialLast<500)return;radialLast=now;
    try{const field=ctx.getLumenField?.();if(!field)throw Error('NO_SOURCE_FIELD');
     const p=ebusProbe.snapshot(),basis=probeBasis(p.mode==='radial'?p.extensionMm:0),args={...basis,field,mmPerUnit:getMmPerSceneUnit()*(ctx.getReferenceMotionFactor?.()||1),rangeMm:radialRange,coupling:radialCoupling};
     if(p.mode==='radial'&&(p.extensionMm<=0||!probeClearance(p.extensionMm)))radialEvidence={state:p.extensionMm<=0?'PROBE_STOWED':'CLEARANCE_BLOCKED',rays:[],rangeMm:radialRange,coupling:radialCoupling};
     else radialEvidence=p.mode==='convex'?global.PulmoXREBUS.sector(args):global.PulmoXRRadialImaging.scan(args);
    }catch(error){radialEvidence={state:'SCAN_UNAVAILABLE',reason:String(error?.message||error).slice(0,80),coupling:radialCoupling};}
    if(ebusProbe.snapshot().mode==='convex')global.PulmoXREBUS.paint(radialCanvas,radialEvidence);else global.PulmoXRRadialImaging.paint(radialCanvas,radialEvidence);radialTexture.needsUpdate=true;paintEBUSStatus();paintEBUSControls();
  }
  function monitorStrip(y){
    const canvas=document.createElement('canvas');canvas.width=1024;canvas.height=74;
    const ctx=canvas.getContext('2d');
    const texture=new THREE.CanvasTexture(canvas);texture.encoding=THREE.sRGBEncoding;
    const mesh=new THREE.Mesh(new THREE.PlaneGeometry(.94,.056),
      new THREE.MeshBasicMaterial({map:texture,side:THREE.DoubleSide,
        depthTest:false,depthWrite:false}));
    mesh.material.depthTest=true;mesh.material.depthWrite=true;mesh.position.set(0,y,.004);mesh.renderOrder=31;
    monitorRoot.add(mesh);
    return {canvas,ctx,texture};
  }
  const topStrip=monitorStrip(.294),bottomStrip=monitorStrip(-.303);
  function updateRegionalOverlay(now){
    if(!regionalOverlay&&!regionalDisplay)return;
    if(!regionalOverlay){regionalOverlay=new THREE.Group();regionalOverlay.name='AG03 regional reference ventilation display';for(const l of lobes){const marker=new THREE.Mesh(new THREE.SphereGeometry(.035,12,8),new THREE.MeshBasicMaterial({color:0x77aabb,transparent:true,opacity:.85,depthWrite:false}));marker.userData.lobe=l.id;regionalOverlay.add(marker);}mGrp.add(regionalOverlay);}
    regionalOverlay.visible=regionalDisplay&&mode==='procedure'&&getMeshMode()==='reference';if(!regionalOverlay.visible||now-regionalLast<400)return;regionalLast=now;const values=regionalEvidence.snapshot().regions;const baseline=.0025/5;for(const marker of regionalOverlay.children){const l=lobes.find(v=>v.id===marker.userData.lobe);if(!l)continue;l.mesh.geometry.computeBoundingBox();const center=l.mesh.geometry.boundingBox.getCenter(new THREE.Vector3()).applyMatrix4(l.mesh.matrixWorld);marker.position.copy(mGrp.worldToLocal(center));const value=values[l.id]?.netM3;const scale=upgrade.regionalDisplayScale(value,baseline);marker.visible=scale!==null;if(scale!==null){marker.scale.setScalar(1+8*(scale-1));marker.material.color.setHex(scale>=1?0x6da9bd:0xc4a076);}}}
  function paintMonitorChrome(){
    const settings=station.snapshot(),seg=SEG_MAP[scope.segId],live=liveVideo.snapshot(videoClock);
    monitorHousing.setStatus(monitorStatus==='live'&&!live.fresh?'unavailable':monitorStatus);
    const state=monitorStatus==='live'?(live.fresh?'LIVE SIM':'PAUSED'):monitorStatus==='unavailable'?'UNAVAILABLE':monitorStatus.toUpperCase();
    const blocked=Boolean(scope.motionEvidence?.blocked),pending=shaftEvidence.reason==='CURRENT_SHAFT_CERTIFICATE_PENDING';
    const status=blocked?'BLOCKED':pending?'CHECK PENDING':scopeTarget.width+'×'+scopeTarget.height+' / '+settings.fovDegrees+'°';
    const detail=monitorStatus==='live'&&!live.fresh?'LAST SUCCESSFUL FRAME / INSERTION PAUSED':blocked?String(scope.motionEvidence.reason||'RETRACT').replaceAll('_',' '):'Path '+Math.round(scope.depth)+' mm';
    function draw(id,strip,kicker,main,rightText,warning=false){
      uiPaintCache.paint(id,[kicker,main,rightText,warning],()=>{const c=strip.ctx,w=strip.canvas.width,h=strip.canvas.height;
       c.clearRect(0,0,w,h);c.fillStyle=spatialUI.C.surface;c.fillRect(0,0,w,h);
       c.fillStyle=warning?spatialUI.C.warn:spatialUI.C.accent;c.fillRect(0,0,5,h);
       spatialUI.text(c,kicker,18,24,w*.62,{size:20,min:18,weight:550,color:spatialUI.C.muted});
       spatialUI.text(c,main,18,61,w*.62,{size:34,min:25,weight:600});
       spatialUI.text(c,rightText,w-18,53,w*.32,{size:31,min:24,align:'right',weight:600,color:warning?spatialUI.C.warn:spatialUI.C.accent});
       strip.texture.needsUpdate=true;
      });
    }
    draw('monitor-top',topStrip,'REFERENCE ENDOSCOPY · SIMULATION',seg?.name||'Reference airway',state+(live.sourceFps!==null?' '+Math.round(live.sourceFps)+' fps':''),state!=='LIVE SIM');
    draw('monitor-bottom',bottomStrip,'SEG '+scope.segId,detail,status,blocked||pending);
  }
  scopeScreen=monitorRoot;scopeScreen.visible=false;scene.add(scopeScreen);
  // A dedicated, world-space, interactive procedure window. Its content
  // originates only from SEG_MAP, the real scope state, and the selected
  // original instrument. No overlay on the primary endoscope pixels.
  const guideCanvas=document.createElement('canvas');
  guideCanvas.width=1024;guideCanvas.height=680;
  guideCtx=guideCanvas.getContext('2d');
  guideTex=new THREE.CanvasTexture(guideCanvas);guideTex.encoding=THREE.sRGBEncoding;
  guidePlane=new THREE.Mesh(new THREE.PlaneGeometry(.90,.60),
    new THREE.MeshBasicMaterial({map:guideTex,transparent:true,
      side:THREE.DoubleSide,depthTest:false,depthWrite:false}));
  guidePlane.renderOrder=41;guidePlane.visible=false;
  guidePlane.name='xr14-original-procedure-guide';scene.add(guidePlane);
  const guideSpatialSurface=spatialGeometry.create(THREE,guidePlane,{width:.90,height:.60,radius:2.25,deckStart:.595,footerStart:.965,texture:guideTex,depth:.023});
  const guideStages=['ORIENT','NAVIGATE','CHOOSE','INSTRUMENT','REVIEW'];
  function paintGuide(){
    if(!guideCtx||!guideTex)return;
    if(active&&!guidePlane.visible){uiPaintCache.hidden();return;}
    delete controlTypography.guide;
    const route=global.PulmoXRProcedureGuide.route({segments:SEG_MAP,segmentId:scope.segId,position:scope.t,lengthMm:id=>(pathCurves[id]?.getLength()||0)*getMmPerSceneUnit()});
    const state=global.PulmoXRProcedureGuide.describe({
      segmentId:scope.segId,segment:SEG_MAP[scope.segId],segments:SEG_MAP,
      position:scope.t,atBranch:scope.atBranch,clinicalMode:getClinMode(),
      clearance:clearanceState(),monitorStatus,guideStep
    });
    guideLastState=state;
    const c=guideCtx,w=guideCanvas.width,h=guideCanvas.height;
    spatialUI.frame(c,w,h);
    spatialUI.text(c,'PulmoSIMU  /  Procedure guide',42,46,w*.62,{size:24,weight:550,color:spatialUI.C.muted});
    spatialUI.text(c,'Step '+(guideStep+1)+'/5  ·  '+spatialUI.label(guideStages[guideStep]),w-42,46,w*.32,{size:24,align:'right',color:spatialUI.C.accent});
    spatialUI.text(c,spatialUI.label(state.heading),42,110,w-84,{size:44,min:34,weight:530});
    spatialUI.text(c,spatialUI.label(state.location),42,157,w-84,{size:32,weight:500});
    c.fillStyle='#9cb7c2';c.font='26px system-ui';
    c.fillText('GEN '+(state.generation??'—')+
      '    SEGMENT '+scope.segId+'    PATH '+state.progressPercent+'%',42,213);
    c.fillStyle=spatialUI.C.edge;c.fillRect(42,236,w-84,4);
    c.fillStyle=spatialUI.C.accent;c.fillRect(42,236,(w-84)*state.progressPercent/100,4);
    c.fillStyle='#dce8eb';c.font='600 26px system-ui';
    c.fillText(state.tool+'   /   '+state.monitor,42,289);
    c.fillStyle='#aebfc7';c.font='24px system-ui';
    spatialUI.text(c,route.labels.join(' › '),42,337,w-84,{size:25,min:20,color:spatialUI.C.muted});
    c.fillStyle=state.clearance.includes('BLOCKING')?'#e8b99d':'#93adba';
    c.font='23px system-ui';
    const observed=procedureMetrics.snapshot();
    c.fillText('ROUTE '+Math.round(route.distanceMm)+' MM · VISITED '+observed.visitedSegments+'/'+observed.totalSegments+' SEGMENTS',42,378);
    const candidates=junctionRows();const branches=Array.from({length:Math.max(2,state.branches.length)},(_,i)=>({id:'guide-branch'+i,label:(state.branches[i]?.label||'NO SOURCE BRANCH')+(candidates[i]?.available===false?' / '+(candidates[i].reason==='DIAMETER_LIMIT'?'TOO WIDE / WITHDRAW':(candidates[i].reason||'BLOCKED').replaceAll('_',' ')):Number.isFinite(candidates[i]?.entryPreviewMm)?' / '+candidates[i].entryPreviewMm.toFixed(1)+' MM ENTRY':''),disabled:!state.branches[i]?.enabled||!candidates[i]?.available||accessoryDeployed()||probeLocked()||Boolean(physicalControl?.snapshot().armed),u:.04+i*.92/Math.max(2,state.branches.length),v:.60,w:.88/Math.max(2,state.branches.length),h:.14}));
    guideHitboxes=[
      ...branches,
      {id:'scope-back',label:'RETRACT',disabled:accessoryDeployed()||probeLocked()||Boolean(physicalControl?.snapshot().armed),u:.04,v:.76,w:.43,h:.10},
      {id:'scope-forward',label:'ADVANCE',disabled:accessoryDeployed()||probeLocked()||Boolean(physicalControl?.snapshot().armed),u:.52,v:.76,w:.43,h:.10},
      {id:'scope-center-tip',label:'CENTER TIP',disabled:accessoryDeployed()||probeLocked()||Boolean(physicalControl?.snapshot().armed),u:.04,v:.88,w:.25,h:.08},
      {id:'guide-next',label:'NEXT STEP',disabled:guideStep===4,u:.31,v:.88,w:.20,h:.08},
      {id:'guide-tool',label:'TOOL MODE',disabled:false,u:.53,v:.88,w:.20,h:.08},
      {id:'guide-hide',label:'MINIMIZE',disabled:false,u:.75,v:.88,w:.21,h:.08}
    ];
    for(const a of guideHitboxes){
      const x=a.u*w,y=a.v*h,width=a.w*w,height=a.h*h;
      const hovered=hoverPanels.includes(a.id);
      recordControl('guide',spatialUI.control(c,{x,y,w:width,h:height,title:a.label,hovered,available:!a.disabled,action:a.id,physical:true}));
    }
    spatialUI.text(c,spatialUI.label(state.provenance),42,672,w-84,{size:18,min:17,color:spatialUI.C.fine});
    // Real current instrument commands, deliberately separate from the
    // endoscopic image. Angles are reference actuator inputs, not measured
    // patient mechanics.
    c.fillStyle='#c7d7dc';c.font='23px system-ui';
    c.fillText('TIP H '+Math.round(scope.deflH*CFG.deflMax)+'°  /  V '+
      Math.round(scope.deflV*CFG.deflMax)+'°   ·   SHAFT '+
      Math.round(scope.roll*180/Math.PI)+'°',42,401);
    guideSpatialSurface.setActions(guideHitboxes);guideSpatialSurface.update(hoverPanels);
    guideTex.needsUpdate=true;
    if(scopeScreen.visible)paintMonitorChrome();
  }
  function captureFeed(now){
    if(mode!=='procedure')return;
    videoClock=now;
    if(monitorStatus==='unavailable'&&now<monitorRetryAt)return;
    if(!liveVideo.shouldRender(now,Math.max(videoIntervalFloor,station.snapshot().capture.intervalMs)))return;
    lastFeed=now;
    const previousTarget=rBro.getRenderTarget();
    const previousXR=rBro.xr.enabled;
    const previousAspect=camScope.aspect,previousFov=camScope.fov;
    const menuWasVisible=worldMenu.visible,roomWasVisible=room.visible;
    const guideWasVisible=guidePlane?.visible||false;
    const monitorWasVisible=scopeScreen.visible;
    const originalBg=scene.background;
    const hidden=[...(ctx.getEndoscopeHiddenObjects?.()||[]),routeOverlay,regionalOverlay,toolProxyOverlay,videoScope.group,insertedShaft.mesh,ebusVisual.group,patientStation.group,spatialVisual.group,planeMask.group,ebusScreen,endoscopyTower.group,ultrasoundTower.group,compactDock,embodiment.group,examVisual,alignmentGroup,...contactMarkers,...laserTips,...laserLines].filter(Boolean).map(o=>[o,o.visible]);
    try{
      for(const [o] of hidden)o.visible=false;
      // The endoscopic feed needs an opaque background even over passthrough.
      if(xrPresentation==='ar')scene.background=new THREE.Color(0x04080f);
      scopeScreen.visible=false;worldMenu.visible=false;room.visible=false;
      if(guidePlane)guidePlane.visible=false;
      // Three.js replaces auxiliary cameras while XR rendering is enabled.
      // Disable only for the offscreen pass, then restore in finally.
      rBro.xr.enabled=false;
      camScope.aspect=scopeTarget.width/scopeTarget.height;
      camScope.fov=global.PulmoXRVideoScope.verticalFov(station.snapshot().fovDegrees,camScope.aspect);
      camScope.updateProjectionMatrix();
      rBro.setRenderTarget(scopeTarget);
      rBro.clear(true,true,true);
      accessory.update(camScope,channel.snapshot(),(ctx.getReferenceMotionFrame?.()||mGrp).getWorldScale(new THREE.Vector3()).x/getMmPerSceneUnit());
      if(ctx.renderEndoscope)ctx.renderEndoscope();else rBro.render(scene,camScope);
      opticalResponse?.update({near:camScope.near,far:camScope.far,scale:mGrp.getWorldScale(new THREE.Vector3()).x,mmPerUnit:getMmPerSceneUnit(),enabled:opticsEnabled});
      monitorStatus='live';monitorError=null;
      monitorImage.visible=true;
    }catch(error){
      monitorStatus='unavailable';
      monitorError=String(error?.message||error).slice(0,140);
      monitorImage.visible=false;
      console.warn('PulmoSIMU endoscopic render target unavailable',monitorError);
    }finally{
      try{rBro.setRenderTarget(previousTarget)}catch(error){
        monitorStatus='unavailable';
        monitorError=String(error?.message||error).slice(0,140);
      }
      rBro.xr.enabled=previousXR;
      // r147 owns the XR render target for both base and projection layers.
      // Restore the exact frame target before the stereo pass.
      if(previousXR&&rBro.xr.isPresenting&&previousTarget===null){
        monitorStatus='unavailable';
        monitorError='XR frame target unavailable after scope pass';
        monitorImage.visible=false;
      }
      camScope.aspect=previousAspect;camScope.fov=previousFov;camScope.updateProjectionMatrix();
      scene.background=originalBg;
      worldMenu.visible=menuWasVisible;
      if(guidePlane)guidePlane.visible=guideWasVisible;
      room.visible=roomWasVisible;
      accessory.group.visible=false;
      scopeScreen.visible=monitorWasVisible;
      for(const [o,visible] of hidden)o.visible=visible;
      // One failed offscreen pass must not disable the monitor for the entire
      // session. Retry is bounded by backoff and always source-rendered.
      if(monitorStatus==='unavailable'){
        monitorFailures++;
        monitorRetryAt=now+Math.min(8000,500*Math.pow(2,Math.min(4,monitorFailures-1)));
        monitorImage.visible=false;
      }else if(monitorStatus==='live'){
        monitorFrames++;liveVideo.record(now);if(monitorFailures){monitorRecoveries++;monitorFailures=0;monitorRetryAt=0;}
      }
    }
  }
  for(let i=0;i<2;i++){
    scene.add(handProxies[i],handRayObjects[i]);
    const marker=new THREE.Mesh(new THREE.SphereGeometry(.009,8,6),
      new THREE.MeshBasicMaterial({color:0xc0dce0,transparent:true,opacity:.76,depthTest:false}));
    marker.visible=false;marker.renderOrder=36;scene.add(marker);contactMarkers.push(marker);
  }
  // Cumulative local readability evidence, based on sampled virtual geometry only.
  function createXRQualityEvidence(){let samples=0,panels={};return {observe(observations){samples++;for(const [id,v] of Object.entries(observations)){if(!Number.isFinite(v.estimatedGlyphArcmin))continue;const p=panels[id]||(panels[id]={samples:0,belowTarget:0,minGlyphArcmin:null,truncatedObservations:0});p.samples++;if(v.state!=='TARGET_GEOMETRY_MET')p.belowTarget++;p.minGlyphArcmin=p.minGlyphArcmin===null?v.estimatedGlyphArcmin:Math.min(p.minGlyphArcmin,v.estimatedGlyphArcmin);if(v.truncatedLabels>0)p.truncatedObservations++;}},snapshot(){return {schema:'pulmosimu.xr.quality-evidence/1',observationTicks:samples,panels:Object.fromEntries(Object.entries(panels).map(([k,v])=>[k,{...v,minGlyphArcmin:Math.round(v.minGlyphArcmin*100)/100}])),geometricReadabilityOnly:true,physicalReadabilityVerified:false,physicalOcclusionVerified:false};},reset(){samples=0;panels={};}};}
  const xrQualityEvidence=createXRQualityEvidence();
  function sampleVisualGeometry(now){if(now-visualLast<500)return;visualLast=now;const next={};
    for(const [name,obj,height,canvas,parent] of [['console',worldMenu,.48,600,null],['guide',guidePlane,.60,680,null],['rail',compactDock,.112,180,null],['monitorControls',monitorToolbar,.078,128,scopeScreen],['ebusControls',ebusToolbar,.078,150,ebusScreen]]){
      if(!obj.visible||parent&&!parent.visible||!controlTypography[name])continue;
      const font=controlTypography[name].minimumFontPx,p=obj.getWorldPosition(new THREE.Vector3()),s=obj.getWorldScale(new THREE.Vector3()),q=obj.getWorldQuaternion(new THREE.Quaternion()),toHead=head.clone().sub(p);const d=toHead.length(),normal=new THREE.Vector3(0,0,1).applyQuaternion(q);
      const observation=spatialExperience.readability({heightM:height,canvasHeight:canvas,fontPx:font,scale:s.y,distanceM:d,incidence:Math.min(1,Math.abs(normal.dot(toHead.normalize())))});
      if(observation)next[name]={...observation,actualCanvasControlFontPx:font,labels:controlTypography[name].labels,truncatedLabels:controlTypography[name].truncated,physicalReadabilityVerified:false};
    }visualEvidence=next;xrQualityEvidence.observe(next);
  }
  function updatePointerAim(now){
    if(!active||now-lastAimTime<45)return;
    lastAimTime=now;
    let hoverChanged=false;
    for(let i=0;i<2;i++){
      const laser=laserLines[i],tip=laserTips[i];
      if(!laser||!tip)continue;
      const handRay=Boolean(handSeen[i]&&handRayFresh[i]),rayParent=handRay?handRayObjects[i]:hands[i];if(rayParent&&laser.parent!==rayParent)rayParent.add(laser);
      const available=Boolean(currentControllerRay[i]||handRay)&&(placed||xrPresentation==='ar');
      laser.visible=Boolean(available&&!directHandCapture[i]&&!(handSeen[i]&&(grabSource[i]==='hand'||(handProcedure&&(handSide[i]==='right'?handHeld:handShaftHeld)))));
      tip.visible=false;aimTargets[i]=null;
      if(directHandCapture[i]){const next=directHandHover[i];if(hoverPanels[i]!==next){hoverPanels[i]=next;hoverChanged=true;}continue;}
      if(available&&!laser.visible){if(hoverPanels[i]!==null){hoverPanels[i]=null;hoverChanged=true;}continue;}
      if(!available){
        if(hoverPanels[i]!==null){hoverPanels[i]=null;hoverChanged=true}
        continue;
      }
      // XR-12: the *same* nearest-hit router handles hover, click and grip.
      const {panel,organ,choice}=choosePointer(i,handRay?'hand':'controller');
      if(handRay&&choice.kind==='none')laser.visible=false;
      const nextHover=choice.kind==='panel'?choice.action:null;
      if(hoverPanels[i]!==nextHover){
        if(nextHover)haptic(i,.09,16);
        hoverPanels[i]=nextHover;hoverChanged=true;
      }
      if(choice.kind==='panel')
        aimTargets[i]={kind:'panel',hit:true,action:choice.action,distanceM:choice.distanceM};
      else if(choice.kind==='anatomy')
        aimTargets[i]={kind:'anatomy',hit:true,reason:organ.reason,distanceM:choice.distanceM};
      else if(organ)
        aimTargets[i]={kind:'none',hit:false,reason:organ.reason,distanceM:null};
      // Pointer never extends through the foremost actual surface.
      const distance=choice.kind==='none'?1.10:choice.distanceM;
      laser.scale.z=Math.max(.05,Math.min(3.5,distance));
      laser.material.color.setHex(choice.kind==='panel'?0xd8e6ed:
        choice.kind==='anatomy'?0xb4c9d2:0x84939c);
      laser.material.opacity=choice.kind==='none'?.25:.95;
      const point=choice.kind==='panel'?panel?.point:
        choice.kind==='anatomy'?organ?.point:null;
      if(point){
        tip.position.copy(point);tip.visible=true;
        tip.material.color.setHex(choice.kind==='panel'?0xd8e6ed:0xb4c9d2);
      }
    }
    if(hoverChanged)paint();
  }
  for(let i=0;i<2;i++){
    const controller=rBro.xr.getController(i),grip=rBro.xr.getControllerGrip(i);
    hands[i]=controller;grips[i]=grip;scene.add(controller,grip);
    const line=new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(0,0,-1)]),
      new THREE.LineBasicMaterial({color:i?0xb6d1d9:0x789ba9,transparent:true,opacity:.45}));
    line.scale.z=3.5;line.visible=false;controller.add(line);
    laserLines[i]=line;
    const tip=new THREE.Mesh(new THREE.SphereGeometry(.012,10,8),
      new THREE.MeshBasicMaterial({color:0x7be3dd,depthTest:false,depthWrite:false}));
    tip.renderOrder=38;tip.visible=false;scene.add(tip);
    laserTips[i]=tip;
    controller.addEventListener('connected',event=>{
      controllerSide[i]=event.data?.handedness||null;
      controllerSources[i]=event.data||null;
      inputRecovery[i].reset();currentControllerPose[i]=false;currentControllerRay[i]=false;
      mapButtons[i].length=0;squeezeHeld[i]=false;
      health.event('controllerConnected');
    });
    controller.addEventListener('selectstart',event=>{
      // Hand selectstart is the physical pinch handled by XRJointPose.
      // Mark the corresponding gamepad edge handled to prevent a duplicate
      // procedure action when both WebXR events and buttons report the press.
      if(!event.data?.hand&&currentControllerPose[i]&&instrument.selectionSource(controllerSources[i]?.gamepad)==='WEBXR_EVENT'&&!mapButtons[i][0]){
        // Calibration capture belongs to the frame-polled path.
        if(controllerSide[i]==='right'&&spatialCal.snapshot().armed)return;
        mapButtons[i][0]=true;
        onTrigger(i);
      }
    });
    controller.addEventListener('selectend',event=>{
      if(!event.data?.hand){if(instrument.selectionSource(controllerSources[i]?.gamepad)==='WEBXR_EVENT'){mapButtons[i][0]=false;uiFocus[i].update(false,squeezeHeld[i]);}release(i,'controller','trigger');}
    });
    controller.addEventListener('squeezestart',event=>{
      if(event.data?.hand||!currentControllerPose[i]||squeezeHeld[i])return;
      squeezeHeld[i]=true;
      startGrab(i,'controller','grip');
    });
    controller.addEventListener('squeezeend',()=>{
      squeezeHeld[i]=false;if(instrument.selectionSource(controllerSources[i]?.gamepad)==='WEBXR_EVENT')uiFocus[i].update(Boolean(mapButtons[i][0]),false);
      release(i,'controller','grip');
    });
    controller.addEventListener('disconnected',()=>{
      health.event('controllerDisconnected');
      release(i,'controller');controllerSide[i]=null;controllerSources[i]=null;uiFocus[i].reset();travelGates[i].reset();inputRecovery[i].reset();currentControllerPose[i]=false;currentControllerRay[i]=false;
      toolProxyOverlay.visible=false;
      mapButtons[i].length=0;squeezeHeld[i]=false;
      if(laserLines[i])laserLines[i].visible=false;
      if(laserTips[i])laserTips[i].visible=false;
      scope.velocity=0;
    });
  }
  // Event buttons and actual headset session lifecycle
  button=document.createElement('button');
  button.type='button';button.id='pulmo-procedural-xr';
  button.textContent='ENTER PROCEDURAL XR';
  Object.assign(button.style,{position:'fixed',bottom:'18px',right:'18px',zIndex:10020,
    padding:'13px 19px',border:'1px solid #9ebfc8',background:'#0e2029',
    color:'#d9edf1',font:'600 12px system-ui',cursor:'pointer',borderRadius:'4px'});
  global.document.body.appendChild(button);
  // User-initiated local export after XR exit. Aggregates only, no patient
  // imaging, 6DoF tracking poses, trajectories, geometry or uploads.
  const reportButton=document.createElement('button');
  reportButton.type='button';reportButton.id='pulmo-xr-session-report';
  reportButton.textContent='EXPORT XR SESSION REPORT';
  Object.assign(reportButton.style,{position:'fixed',bottom:'74px',right:'18px',
    zIndex:10020,padding:'9px 13px',border:'1px solid #516b76',
    background:'#13212a',color:'#c6d8de',font:'500 11px system-ui',
    cursor:'pointer',borderRadius:'3px',display:'none'});
  global.document.body.appendChild(reportButton);
  const traceSummary=()=>{
    const {observation,...evidence}=replay.snapshot();
    return evidence; // No raw external trace rows in XR session reports.
  };
  const scienceSnapshot=()=>global.PulmoXRScience?.classify({
    modelRole:getMeshMode(),ctStudy:getCTStudy?.()||null,
    referenceSolverReady:Boolean(global.PulmoXRReferencePhysics?.step),
    geometryValidated:false,airwayReviewed:false,motionStudy:null
  })||null;
  const localSessionReport=()=>({
    release:'UI13 · Integrated PulmoSIMU Research XR (UNVALIDATED)',
    xrQualityEvidence:xrQualityEvidence.snapshot(),
    spatialErgonomics:{observations:visualEvidence,contextActions,composition:compositionEvidence,physicalReadabilityVerified:false},
    presentationOptimization:endedXRGeometry?.presentationOptimization||uiPaintCache.snapshot(),
    session:health.snapshot(),
    interactionAttempts:{...attempts},
    quantitativeProcedure:procedureMetrics.snapshot(),
    localMotionReview:{...localRecording.snapshot(),rawTrajectoryIncluded:false,localObserverActive:!!localShare,remoteCollaboration:false},
    integratedUpgrade:{workspaceMoves,travel:{enabled:travelMode,acceptedStickCommands:travelSteps,blockedStickCommands:travelBlocked,stepM:.35,turnDeg:30,physicalRoomCollisionVerified:false},mrQuality:mrQuality.snapshot(),mrAnchorFault,coupling:couplingEvidence.snapshot(),regional:regionalEvidenceFinal||regionalEvidence.snapshot(),regionalDisplay:'REGIONAL_FLOW_DERIVED_MARKERS_ONLY',accessory:accessoryEvidence,contactProxy,environment:environmentEvidence,panelMoves,handGrasped:handGrasped.slice()},
    spatialRegistration:registrationEvidence,
    passiveContactInterface:contactEvidence,
    hapticLab:hapticFinal||{contact:hapticEvidence,cues:cueEngine.snapshot(),sensor:sensorObserver.snapshot(performance.now()),dryRun:hapticDryRun.snapshot()},
    respiratoryMotion:motionReport||motionEvidence,
    ebusInstrument:ebusProbe.snapshot(),
    radialImaging:radialEvidence?{...radialEvidence,rays:undefined}:null,
    proceduralGuidance:{visible:guideVisible,manualDemoStep:guideStep,
      actions:guideActions,lastSourceState:guideLastState},
    procedureStation:station.snapshot(),
    XR17CDisplayPath:displayPath.snapshot(),
    lumenSurface:ctx.getLumenEvidence?.()||null,
    nativeQuadEvidence:endedXRGeometry?.nativeQuadEvidence||nativeQuad?.snapshot()||null,
    calibratedSimulatorInput:physicalControl?.snapshot()||null,
    XR17CInstrumentTrace:traceSummary(),
    XR17CTrackedControllerProxy:toolProxy.snapshot(),
    embodiment:{...embodiment.snapshot(),handProcedure,handHeld,bodyEnabled,procedureInputPreference,procedureInputChanges,procedureInputFacts:procedureInputFacts(),clinicalNavigation:false,handInteraction:handIntent.map((g,i)=>({tracking:g.snapshot(),touch:handTouch[i].snapshot()})),manipulation:{mode:handTransformMode,axis:handAxis,directGrasps:handDirectGrasps,pairFrames:handPairFrames,pairPauses:handPairPauses,physicalAccuracyVerified:false,gain:handGain},instrumentHands:{steering:handSteeringMode,thumb:thumbLever.snapshot(),commandedFeedTravelMm:handFeedMm,shaftHeld:handShaftHeld,physicalCalibration:false}},
    virtualVideoScope:{visible:videoScope.group.visible,clutchHeld,referenceDimensions:videoScope.reference,calibrated:false},
    deviceLab:{depthOpticsAvailable,opticsEnabled,opticsApplied:Boolean(depthOpticsAvailable&&opticsEnabled),shaft:shaftEvidence,channel:channel.snapshot()},
    instrumentInputs:{tipH:scope.deflH,tipV:scope.deflV,shaftRollRad:scope.roll},
    videoCapture:{width:scopeTarget.width,height:scopeTarget.height,
      requestedIntervalMs:Math.max(videoIntervalFloor,station.snapshot().capture.intervalMs),
      framesRendered:monitorFrames},
    sessionType:xrPresentation==='ar'?'mixed-reality-passthrough-preview':'immersive-vr',
    xrCapabilityEvidence:endedXRGeometry?.xrCapabilityEvidence||xrCapabilities.snapshot(),
    mrPlacementEvidence:endedXRGeometry?.mrPlacementEvidence||mrPlacement.snapshot(),
    lastInteractionResult:grabFeedback,
    xrGeometryAtExit:endedXRGeometry,
    maximumModelSpanM:limits.CONFIG.maximumSpanM,
    scienceIntegrity:scienceSnapshot(),
    spatialCT:endedXRGeometry?.spatialCT||ctSpatial?.snapshot()||null,
    manipulationBenchmark:benchmark.snapshot(),
    spatialAlignmentBenchmark:alignment.snapshot(),
    bronchoscopyBenchmark:procedureTrial.snapshot(),
    comparativeInteractionResearch:researchSummary(),
    examination:examFinal||examSnapshot(),
    handWorkspace:{reachProfile,handPanelMoves,trackingLossReleases:handPanelLosses,blockedCandidateFrames:handPanelBlocked,physicalReachVerified:false,physicalOcclusionVerified:false},
    E4Acceptance:global.PulmoXRAcceptance?.assess({
      session:health.snapshot(),xrGeometryAtExit:endedXRGeometry,
      endoscopeMonitor:{status:monitorStatus,framesRendered:monitorFrames},
      scienceIntegrity:scienceSnapshot()
    })||null,
    scaleClamps,workspaceClamps,
    endoscopeMonitor:{status:monitorStatus,framesRendered:monitorFrames,
      retryFailures:monitorFailures,recoveries:monitorRecoveries},
    videoBudget:monitorBudget.snapshot(),
    clinicalAndPhysicalReview:'EXTERNAL_EVIDENCE_REQUIRED_LOCAL_VALIDATION_LAB',
    integration:'Unified original-engine XR, verified local CT MPR and reference-only R3; CT-specific bronchoscopy and physical/clinical certification remain blocked'
  });
  reportButton.addEventListener('click',()=>{
    const blob=new Blob([JSON.stringify(localSessionReport(),null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob);
    const a=document.createElement('a');
    a.href=url;a.download='pulmosimu-e1-e4-session-report.json';
    document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  });
  global.pulmoXRSessionReport=localSessionReport;
  // Import research trace on the original desktop page, BEFORE entering XR.
  // All measured records remain local; a headset file chooser is never
  // launched while the user is inside an immersive procedure.
  const traceFile=document.createElement('input');
  traceFile.type='file';traceFile.accept='.json,application/json';
  traceFile.id='pulmo-xr-trace-file';traceFile.style.display='none';
  document.body.appendChild(traceFile);
  const traceButton=document.createElement('button');
  traceButton.type='button';traceButton.id='pulmo-xr-trace-import';
  traceButton.textContent='LOAD INSTRUMENT TRACE';
  Object.assign(traceButton.style,{position:'fixed',bottom:'126px',right:'18px',
    zIndex:10019,padding:'8px 12px',border:'1px solid #49626d',
    background:'#14222b',color:'#b6d0d7',font:'500 11px system-ui',
    cursor:'pointer',borderRadius:'3px',display:'none'});
  document.body.appendChild(traceButton);
  traceButton.addEventListener('click',()=>{if(!rBro.xr.isPresenting)traceFile.click()});
  traceFile.addEventListener('change',async()=>{
    const file=traceFile.files?.[0];
    if(!file)return;
    try{
      if(file.size>8_000_000)throw Error('TRACE_FILE_TOO_LARGE');
      const measured=JSON.parse(await file.text());
      const result=replay.load(measured);
      if(!result.ok)throw Error(result.reason);
      traceButton.textContent='TRACE LOADED / '+result.total+' SAMPLES';
      showToast('Independent instrument measurements ready for read-only XR review','info');
    }catch(error){
      showToast('Trace rejected: '+String(error?.message||error).slice(0,100),'warn');
    }finally{traceFile.value=''}
  });
  const researchSetup=document.createElement('details');researchSetup.id='pulmo-xr-research-import';
  researchSetup.innerHTML='<summary>Source research snapshot</summary><p>Import a locally exported XR review snapshot. Read-only; no scope or patient registration.</p><input type="file" accept=".json" aria-label="Research snapshot"><p role="status">No snapshot loaded.</p>';
  researchSetup.querySelector('input').addEventListener('change',async ev=>{
    const file=ev.target.files?.[0];ev.target.value='';if(!file)return;const epoch=++researchLoadEpoch;researchSnapshot=null;researchCanvas=null;
    const status=researchSetup.querySelector('[role="status"]');status.textContent='Reading local snapshot';
    try{if(file.size>1024*1024)throw Error('Snapshot exceeds 1 MiB');const doc=JSON.parse(await file.text());if(epoch!==researchLoadEpoch)return;if(rBro.xr.isPresenting)throw Error('Exit XR before import');researchSnapshot=global.PulmoXRResearchSnapshot.sanitize(doc);if(researchSnapshot.frame){researchCanvas=document.createElement('canvas');researchCanvas.width=160;researchCanvas.height=120;researchCanvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(researchSnapshot.frame.rgba),160,120),0,0);}status.textContent='Loaded / review pending · Expert tools → Virtual workspace → Workspace options → Research evidence';paint();}
    catch(e){if(epoch===researchLoadEpoch){researchSnapshot=null;researchCanvas=null;status.textContent='Rejected: '+e.message;}}
  });
  // Local instrument setup in the same workstation, before entering XR.
  const instrumentSetup=document.createElement('details');
  instrumentSetup.id='pulmo-calibrated-instrument';
  Object.assign(instrumentSetup.style,{position:'fixed',bottom:'166px',right:'18px',
   zIndex:10019,width:'290px',background:'#14222b',color:'#d7e4e8',padding:'8px 12px',
   border:'1px solid #49626d',font:'12px/1.5 system-ui',display:'none'});
  instrumentSetup.innerHTML='<summary>Physical instrument · local setup</summary>'+
   '<p>Research simulator only. Import a measured PULMOSIMU-CALIBRATION/1 file, connect a read-only serial device, then arm. Hold left grip in VR bronchoscopy to move the virtual scope. Release to stop.</p>'+
   '<input type="file" accept=".json,application/json" aria-label="Measured calibration file">'+
   '<p><button type="button" data-op="connect">Connect</button> <button type="button" data-op="arm">Arm simulator</button> <button type="button" data-op="stop">Stop</button></p>'+
   '<p role="status">No device connected.</p>';
  document.body.appendChild(instrumentSetup);
  const inputStatus=instrumentSetup.querySelector('[role="status"]');
  let calibrationLoaded=false,serialConnecting=false;
  const inputStatusRefresh=()=>{
    const a=physicalControl?.snapshot(),s=serialInput?.status(),live=sensorObserver.snapshot(performance.now());
    inputStatus.textContent=(calibrationLoaded?'Calibration loaded':'Calibration required')+' · '+
      (s?.state||'DISCONNECTED')+' · '+(a?.reason||'UNAVAILABLE')+' · '+live.state+' · '+(live.motion?live.motion.insertionMm.toFixed(1)+' mm / '+live.motion.shaftRollDeg.toFixed(1)+'°':'No fresh motion')+' · '+(live.reportedAxialForceN===null?'No fresh load':live.reportedAxialForceN.toFixed(2)+' N device-reported');
  };
  if(physicalCalibration&&physicalControl&&global.PulmoXRReadOnlySerial){
   serialInput=global.PulmoXRReadOnlySerial.create({navigatorObject:navigator,
    onLine:(line,now)=>{const observed=sensorObserver.ingest(line,now);if(observed.kind==='motion'&&physicalControl.snapshot().armed){if(!observed.accepted){physicalControl.stop(observed.reason);hapticDryRun.stop('MOTION_FRAME_REJECTED');return;}const result=physicalCalibration.ingest(line,now);if(!result.accepted){physicalControl.stop(result.reason);hapticDryRun.stop(result.reason);}}},
    onState:s=>{if(s.state==='DISCONNECTED'){if(physicalControl.snapshot().armed)physicalControl.stop('SERIAL_DISCONNECTED');hapticDryRun.stop('SERIAL_DISCONNECTED');sensorObserver.reset();}inputStatusRefresh();}
   });
  }
  instrumentSetup.querySelector('input').addEventListener('change',async e=>{
    try{physicalControl?.stop('CALIBRATION_REPLACED');hapticDryRun.stop('CALIBRATION_REPLACED');calibrationLoaded=false;
     const file=e.target.files?.[0];if(!file||file.size>100000)throw Error('INVALID_CALIBRATION_FILE');
     physicalCalibration.configure(JSON.parse(await file.text()));calibrationLoaded=true;
     inputStatusRefresh();
    }catch(err){inputStatus.textContent='Calibration rejected: '+String(err.message).slice(0,100)}
    finally{e.target.value=''}
  });
  instrumentSetup.querySelector('[data-op="connect"]').addEventListener('click',async()=>{
    if(serialConnecting)return;
    serialConnecting=true;
    try{if(!serialInput)throw Error('LOCAL_SERIAL_UNAVAILABLE');sensorObserver.reset();await serialInput.connect()}
    catch(err){inputStatus.textContent=String(err.message).slice(0,120)}
    finally{serialConnecting=false}
  });
  instrumentSetup.querySelector('[data-op="arm"]').addEventListener('click',()=>{
    try{if(!calibrationLoaded||serialInput?.status().state!=='ACQUIRING')throw Error('CALIBRATION_AND_CONNECTED_DEVICE_REQUIRED');
      if(!confirm('Arm the virtual reference simulator only? Physical measurement accuracy has not been independently verified.'))return;
      physicalControl.arm();inputStatusRefresh();
    }catch(err){inputStatus.textContent=String(err.message).slice(0,120)}
  });
  instrumentSetup.querySelector('[data-op="stop"]').addEventListener('click',()=>{
    physicalControl?.stop('OPERATOR_STOP');hapticDryRun.stop('OPERATOR_STOP');void serialInput?.disconnect();inputStatusRefresh();
  });
  addEventListener('pagehide',()=>{stopRecording('PAGE_EXIT');hapticDryRun.stop('PAGE_EXIT');physicalControl?.stop('PAGE_EXIT');void serialInput?.disconnect()});
  const sensorStatusTimer=setInterval(()=>{if(instrumentSetup.open&&!rBro.xr.isPresenting)inputStatusRefresh();},250);
  addEventListener('pagehide',()=>clearInterval(sensorStatusTimer),{once:true});
  const syncTraceButton=()=>{
    const splash=document.getElementById('splash');
    traceButton.style.display=!rBro.xr.isPresenting&&splash?.style.display==='none'
      ?'block':'none';
    instrumentSetup.style.display=traceButton.style.display;
  };
  const splash=document.getElementById('splash');
  if(splash&&typeof MutationObserver!=='undefined'){
    new MutationObserver(syncTraceButton).observe(splash,
      {attributes:true,attributeFilter:['style']});
  }
  syncTraceButton();
  // AR is an explicit, capability-gated alternative session for the SAME
  // original engine. Quest 2 displays grayscale camera passthrough. Browser
  // alpha compositing reveals the room; no fabricated room scan or occlusion.
  arButton=document.createElement('button');
  arButton.type='button';arButton.id='pulmo-passthrough-ar';
  arButton.textContent='Enter mixed reality';
  Object.assign(arButton.style,{position:'fixed',bottom:'18px',right:'241px',
    zIndex:10020,padding:'13px 16px',border:'1px solid #9ab8bd',
    background:'#15252d',color:'#d4e5ea',font:'600 12px system-ui',
    cursor:'pointer',borderRadius:'4px',display:'none'});
  document.body.appendChild(arButton);
  async function enterXR(presentation){
    if(rBro.xr.isPresenting){await rBro.xr.getSession()?.end();return}
    try{
      const splash=document.getElementById('splash'),app=document.getElementById('app');
      if(splash)splash.style.display='none';if(app)app.style.display='flex';
      onResize();
      // invoke request synchronously from this click: do NOT await probe()
      // before XR requestSession, or transient browser activation may expire.
      const session=await xrCapabilities.request(presentation);
      // local-floor is not guaranteed for passthrough. A local space is
      // sufficient for hit-test placement and avoids a rejected XR setup.
      const floorGranted=Array.from(session.enabledFeatures||[]).includes('local-floor');trackedFloor=presentation==='vr'&&floorGranted;
      rBro.xr.setReferenceSpaceType(presentation==='ar'||!floorGranted?'local':'local-floor');
      xrPresentation=presentation;
      xrCapabilities.bind(session,presentation);
      try{await rBro.xr.setSession(session)}
      catch(error){
        xrCapabilities.end('three-session-rejected');
        try{await session.end()}catch{}
        throw error;
      }
    }catch(error){
      xrCapabilities.failure(error);
      xrPresentation='vr';
      runtimeStatus.style.display='block';
      runtimeStatus.textContent='XR ENTRY FAILED / '+String(error?.message||error).slice(0,160);
      showToast((presentation==='ar'?'MR passthrough':'Quest XR')+
        ' unavailable: '+String(error?.message||error),'warn');
      console.warn('PulmoSIMU WebXR entry',error);
    }
  }
  button.addEventListener('click',()=>enterXR('vr'));
  arButton.addEventListener('click',()=>enterXR('ar'));
  const runtimeStatus=document.createElement('div');
  runtimeStatus.id='pulmo-xr-runtime-status';
  runtimeStatus.setAttribute('role','status');
  Object.assign(runtimeStatus.style,{position:'fixed',bottom:'114px',right:'18px',
    zIndex:10019,maxWidth:'350px',textAlign:'right',font:'11px/1.6 system-ui',
    color:'#d0e1e6',background:'#14232bcf',padding:'7px 10px',
    border:'1px solid #49636f',borderRadius:'3px',display:'none'});
  document.body.appendChild(runtimeStatus);
  // Consolidate the original controls into one desktop dock; all original IDs and handlers survive.
  const launchDock=document.createElement('aside');launchDock.id='pulmo-launch-dock';launchDock.setAttribute('aria-label','Spatial session controls');
  const dockControls=document.createElement('div');dockControls.className='ps-dock-controls';
  const dockLabel=document.createElement('span');dockLabel.className='ps-dock-label';dockLabel.textContent='Spatial session';
  const motionSetup=document.createElement('details');motionSetup.id='pulmo-motion-review';motionSetup.innerHTML='<summary>Reference motion review</summary><p>Opt-in reference motion only. Export includes head-relative hand/controller trajectories; review before sharing. No room coordinates, patient data or automatic upload.</p><p><button type="button" data-motion="export">Export recording</button> <button type="button" data-motion="clear">Clear recording</button></p><input type="file" accept=".json,application/json" aria-label="Reference motion recording"><p><a href="./experimental/motion-review.html" target="_blank" rel="noopener">Open independent motion reviewer</a></p><p role="status">No recording.</p>';const motionStatus=motionSetup.querySelector('[role="status"]');
  motionSetup.querySelector('[data-motion="export"]').addEventListener('click',()=>{const packet=localRecording.packet();if(!packet){motionStatus.textContent='No recorded samples';return;}const url=URL.createObjectURL(new Blob([JSON.stringify(packet)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='pulmosimu-reference-motion.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);motionStatus.textContent='Local export requested · '+packet.samples.length+' samples';});
  motionSetup.querySelector('[data-motion="clear"]').addEventListener('click',()=>{reviewEpoch++;stopRecording('CLEARED');localRecording.clear();loadRecordedReview(null);motionStatus.textContent='Cleared';});
  motionSetup.querySelector('input').addEventListener('change',async e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;const epoch=++reviewEpoch;try{if(file.size>5*1024*1024||rBro.xr.isPresenting)throw Error('Import local JSON up to 5 MiB outside XR');const packet=reviewEngine.sanitize(JSON.parse(await file.text()));if(epoch!==reviewEpoch||rBro.xr.isPresenting)return;loadRecordedReview(packet);motionStatus.textContent='Read-only review loaded · '+packet.samples.length+' samples';}catch(err){if(epoch===reviewEpoch)motionStatus.textContent='Rejected: '+err.message;}});
  const measuredSetup=document.createElement('details');measuredSetup.id='pulmo-xr-measured-physiology';measuredSetup.innerHTML='<summary>Measured respiratory physiology</summary><p>Import one original processed PhysioNet CSV before entering XR. Open Physiology → Measured respiration (or Research evidence → Measured respiration). No uploads, anatomical movement or procedure coupling.</p><input type="file" accept=".csv,text/csv" aria-label="Measured respiratory CSV"><button type="button">Clear recording</button><p role="status">No recording loaded.</p>';
  const measuredStatus=measuredSetup.querySelector('[role="status"]');
  measuredSetup.querySelector('input').addEventListener('change',async e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;const epoch=++measuredLoadEpoch;measuredReplay.clear();try{if(rBro.xr.isPresenting||file.size>global.PulmoMeasuredPhysiology.maxBytes)throw Error('Import CSV outside XR, up to 16 MB');const bytes=await file.arrayBuffer(),sha=await global.PulmoMeasuredPhysiology.digest(bytes),record=global.PulmoMeasuredPhysiology.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));if(epoch!==measuredLoadEpoch||rBro.xr.isPresenting)return;measuredReplay.load(record,sha);measuredStatus.textContent='Loaded · '+record.sampleCount+' samples · '+record.durationS.toFixed(2)+' s';paint();}catch(err){if(epoch===measuredLoadEpoch)measuredStatus.textContent='Rejected: '+err.message;}});
  measuredSetup.querySelector('button').onclick=()=>{measuredLoadEpoch++;measuredReplay.clear();measuredStatus.textContent='No recording loaded.';paint();};
  addEventListener('pagehide',()=>{measuredLoadEpoch++;measuredReplay.clear();});
  const computedSetup=document.createElement('details');computedSetup.id='pulmo-xr-computed-physiology';computedSetup.innerHTML='<summary>Computed network fields</summary><p>Import a local computed-review JSON exported by the Python workflow before entering XR. Science / Layout → Computed fields. No registration or procedure coupling.</p><input type="file" accept=".json,application/json" aria-label="Computed physiology review"><button type="button">Clear result</button><p role="status">No result loaded.</p>';
  const computedStatus=computedSetup.querySelector('[role="status"]');computedSetup.querySelector('input').onchange=async e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;const epoch=++computedEpoch;computedReview.clear();try{if(rBro.xr.isPresenting||file.size>2000000)throw Error('Import local JSON outside XR, up to 2 MB');const d=JSON.parse(await file.text());if(epoch!==computedEpoch||rBro.xr.isPresenting)return;const s=computedReview.load(d);computedStatus.textContent='Loaded · '+s.channels+' channels · '+s.retained+' retained samples';paint();}catch(err){if(epoch===computedEpoch)computedStatus.textContent='Rejected: '+err.message;}};computedSetup.querySelector('button').onclick=()=>{computedEpoch++;computedReview.clear();computedStatus.textContent='No result loaded.';paint();};addEventListener('pagehide',()=>{computedEpoch++;computedReview.clear();});
  const dockTools=document.createElement('details');dockTools.className='ps-dock-tools';const toolSummary=document.createElement('summary');toolSummary.textContent='Session tools';const toolsPanel=document.createElement('div');toolsPanel.className='ps-tools-panel';toolsPanel.append(traceButton,instrumentSetup,researchSetup,measuredSetup,computedSetup,motionSetup,reportButton);dockTools.append(toolSummary,toolsPanel);
  dockControls.append(dockLabel,arButton,button,dockTools);launchDock.append(runtimeStatus,dockControls);document.body.appendChild(launchDock);
  const syncDock=()=>{launchDock.hidden=rBro.xr.isPresenting||document.getElementById('splash')?.style.display!=='none';};
  if(splash&&typeof MutationObserver!=='undefined')new MutationObserver(syncDock).observe(splash,{attributes:true,attributeFilter:['style']});syncDock();
  function refreshXRAvailability(info){
    const caps=info||xrCapabilities.snapshot(),q=caps.sessions;
    button.disabled=q.vr==='unsupported'||q.vr==='unavailable'||q.vr==='error';
    if(button.disabled)button.textContent='VR unavailable';
    else button.textContent='Enter VR';
    // MR is passthrough only; room anchors and physical occlusion are
    // NOT supported merely because immersive-ar is available.
    arButton.style.display=q.mr==='supported'?'block':'none';
    const wantsMR=new URLSearchParams(location.search).get('entry')==='mr';
    runtimeStatus.style.display=wantsMR?'block':'none';
    if(wantsMR)runtimeStatus.textContent=q.mr==='supported'
      ?'MR passthrough available · room anchors and physical occlusion not verified'
      :q.mr==='checking'
        ?'Checking mixed-reality support · desktop remains available'
        :'MR passthrough unavailable in this browser · use desktop or supported headset';
  }
  refreshXRAvailability();
  void xrCapabilities.probe().then(refreshXRAvailability).catch(error=>{
    xrCapabilities.failure(error);refreshXRAvailability();
  });
  rBro.xr.addEventListener('sessionstart',()=>{
    // Preserve ordinary opaque 2D/VR rendering and fully restore it at exit.
    backgroundBeforeXR=scene.background;fogBeforeXR=scene.fog;
    clearBeforeXR=rBro.getClearColor(new THREE.Color()).clone();
    clearAlphaBeforeXR=rBro.getClearAlpha?.()??1;
    if(xrPresentation==='ar'){
      scene.background=null;scene.fog=null;
      mrHidden=(ctx.getMRHiddenObjects?.()||[]).map(o=>[o,o.visible]);
      for(const [o] of mrHidden)o.visible=false;
      rBro.setClearColor(0x000000,0);
    }
    launchDock.hidden=true;dockTools.open=false;
    health.begin(rBro.xr.getSession()?.frameRate??null);
    displayPath.inspect({session:rBro.xr.getSession(),renderer:rBro,
      gl:rBro.getContext?.()||null});
    nativeQuad?.bind(rBro);
    replay.pause(performance.now());
    traceButton.style.display='none';instrumentSetup.style.display='none';
    qualityStatus=configureComfortRendering();
    reportButton.style.display='none';
    rBro.xr.setReferenceSpace?.(null);clearSpatialCalibration();planeMaskEnabled=false;spatialFinal=null;workspaceMoves=0;workspaceRelayout=false;travelMode=false;travelSteps=0;travelBlocked=0;resetTravelGates();panelOffset=0;panelMoves=0;panelTarget='monitor';handPanelMoves=handPanelLosses=handPanelBlocked=0;reachProfile='standard';panelPinned.clear();panelEdit=null;environmentEvidence=upgrade.observeEnvironment(null);environmentLast=-Infinity;regionalDisplay=false;regionalLast=-Infinity;regionalEvidenceFinal=null;contactProxy={state:'UNAVAILABLE'};sectionAxis='x';sectionFraction=.5;mrAnchorFault=false;accessoryLast=-Infinity;regionalEvidence.reset();mrQuality.reset();couplingEvidence.reset();handGrasped.fill(false);accessoryEvidence={state:'UNAVAILABLE'};
    active=true;placed=false;viewerValid=false;lastFrame=0;lastFeed=0;xrQualityEvidence.reset();resetControllerRecovery();handNeutral.fill(false);resetHandIntent(true);
    lastPanelUpdate=0;scaleMode='comfort';endedXRGeometry=null;
    clinicalBranchSetup=false;guideVisible=xrPresentation==='ar';guideStep=0;guideActions=0;
    campusActive=Boolean(campus&&campusScience&&xrPresentation==='vr'&&(getMeshMode()==='reference'||Boolean(patientData.hostedCampusControls)));campusPending=false;campusTransfers=0;campusMorphIndex=0;campusBench=null;campusScienceError=null;campusLastZone=null;if(campus)campus.group.visible=campusActive;
    procedureAnchor=null;selectGates.forEach(g=>g.reset());uiFocus.forEach(g=>g.reset());videoIntervalFloor=0;monitorBudget=instrument.videoCadenceGovernor();station.reset();const labProfile=global.PulmoLaboratoryBridge?.fromQuery(new URLSearchParams(location.search));if(labProfile)for(const [key,value] of Object.entries(labProfile))station.set(key,value);channel.reset();insertedShaft.hide();opticsEnabled=false;procedureMetrics.reset(SEGS);
    registrationObserver.reset();registrationEvidence=registrationObserver.snapshot();contactEvidence=global.PulmoXRContactInterface.evaluate();resetHapticContext();hapticFinal=null;
    motionEnabled=false;motionEvidence=respiratoryMotion.reset();motionReport=null;ctx.setReferenceMotion?.(1);
    ebusProbe.reset();probeGrip.reset();ebusVisual.hide();radialEnabled=false;radialCoupling='air';radialLast=-Infinity;radialRange=20;radialEvidence=null;bodyEnabled=true;handProcedure=false;procedureInputPreference='auto';procedureInputChanges=0;resetEmbodiedGrip();
    toolProxy.reset();toolProxyOverlay.visible=false;
    physicalBench?.reset();
    scopeTarget.setSize(station.snapshot().capture.width,station.snapshot().capture.height);
    camScope.fov=station.snapshot().fovDegrees;camScope.updateProjectionMatrix();
    viewHistory.clear();analogChangedAt=0;pivotMode='center';axisMode='yaw';
    orientationLocked=false;orientationAnchor=null;ctAxis='axial';
    if(ctSpatial){ctSpatial.dispose();ctSpatial=null;}
    menuPage=patientData.hostedRodControls?'rod':'primary';actionHitbox=panelLayouts[menuPage];
    readingMode=false;monitorFocus=false;visualEvidence={};visualLast=-Infinity;contextActions=0;compositionEvidence=null;compositionCount=0;uiPaintCache.reset();controlTypography={};
    stage.setMode('studio');stage.root.getObjectByName('xr-architectural-datums').visible=false;laboratory.root.visible=!campusActive;chamber.visible=false;floor.material.opacity=0;
    physicsSnapshot=null;physicsError=null;
    global.PulmoXRReferencePhysics?.reset?.();
    handPinched.fill(false);handSeen.fill(false);grabSource.fill(null);
    squeezeHeld.fill(false);aimTargets.fill(null);hoverPanels.fill(null);
    laserLines.forEach(line=>{if(line)line.visible=false});
    laserTips.forEach(tip=>{if(tip)tip.visible=false});
    summonTween=null;lastAimTime=0;
    Object.keys(attempts).forEach(k=>attempts[k]=0);
    grabFeedback='AIM AT LUNG / HOLD TRIGGER OR GRIP';
    scaleClamps=0;workspaceClamps=0;limitsApplied=0;
    contactMarkers.forEach(m=>m.visible=false);
    monitorStatus='not-started';monitorError=null;monitorFrames=0;liveVideo.reset();videoChromeAt=-Infinity;lastVideoFresh=false;
    monitorFailures=0;monitorRecoveries=0;monitorRetryAt=0;
    monitorBudget=instrument.videoCadenceGovernor();
    monitorImage.visible=false;
    originalModelVisibility=mGrp.visible;
    saved={position:mGrp.position.clone(),quaternion:mGrp.quaternion.clone(),
      scale:mGrp.scale.clone(),extIdle:getExtIdle()};
    setExtIdle(false);vrCam.position.set(0,0,0);vrCam.quaternion.identity();
    worldMenu.visible=xrPresentation==='ar';compactDock.visible=false;scopeScreen.visible=false;room.visible=xrPresentation!=='ar';
    mrMenuPositioned=false;
    if(xrPresentation==='ar'){
      mGrp.visible=false; // Never auto-place unregistered geometry over passthrough.
      void mrPlacement.start(rBro.xr.getSession()).then(()=>{
        const state=mrPlacement.snapshot().state;
        grabFeedback=state==='unsupported'?'MR HIT TEST UNAVAILABLE / TRIGGER OR PINCH TO PLACE MANUALLY':'LOOK AT SURFACE / TRIGGER OR PINCH TO PLACE';
        paint();
      });
      grabFeedback='MR SCAN / FIND A REAL SURFACE OR CHOOSE PREVIEW';
    }else mrPlacement.reset();
    mrReticle.visible=false;
    if(guidePlane)guidePlane.visible=false;
    room.position.copy(head).setY(-.02);
    button.textContent='EXIT PROCEDURAL XR';
    arButton.textContent='EXIT MR PREVIEW';
    setMode('anatomy');
    if(xrPresentation==='ar'){menuPage='mr';actionHitbox=panelLayouts.mr;grabFeedback='MR / LOOK AT SURFACE OR USE FLOATING PREVIEW';}
    paint();
    rBro.setAnimationLoop((time,frame)=>{
      if(!active||!rBro.xr.isPresenting)return;
      health.startFrame(time);
      if(!headPose(frame)){
        liveVideo.reset();monitorStatus='not-started';monitorImage.visible=false;campus?.updateIntervention?.(null);campus?.updateHub?.(null);
        localRecording.suspend();resetControllerRecovery();handNeutral.fill(false);resetHandIntent();
        // Tracking loss: never continue the last object or instrument command.
        registrationEvidence=registrationObserver.step({tracked:false});contactEvidence=global.PulmoXRContactInterface.evaluate();hapticDryRun.stop('TRACKING_LOST');hapticEvidence=hapticLab.estimate();lastShaftAt=-Infinity;lastShaftSample=null;
        ctx.setReferenceMotion?.(1);procedureMetrics.suspend();health.event('viewerPoseLost');health.endFrame({poseAvailable:false});
        nativeQuad?.update({visible:false});
        if(physicalControl?.snapshot().armed)physicalControl.stop('TRACKING_LOST');
        viewerValid=false;if(benchAligned){invalidateBench();mGrp.visible=false;placed=false;}clearSpatialCalibration();scope.velocity=0;stopPanelEdit();regionalEvidence.suspend();release(0);release(1);
        ebusVisual.hide();probeGrip.reset();toolProxyOverlay.visible=false;videoScope.group.visible=false;shaftClutch.reset();clutchAxis=null;clutchHeld=false;
        if(mrReticle)mrReticle.visible=false;
        handSeen.fill(false);handPinched.fill(false);handGrasped.fill(false);mrQuality.observe(null);embodiment.reset();resetEmbodiedGrip();handSamples={};handMenuBlocked={left:false,right:false};
        contactMarkers.forEach(marker=>marker.visible=false);
        laserLines.forEach(line=>{if(line)line.visible=false});
        laserTips.forEach(tip=>{if(tip)tip.visible=false});
        return;
      }
      if(workspaceRelayout){workspaceRelayout=false;if(campusPending){campusPending=false;if(patientData.hostedCampusControls)hostedRoomSync(true);else{mGrp.visible=true;frameGroup();}worldMenu.visible=true;openCampusScience();grabFeedback=(patientData.hostedCampusControls?'CASE STATION / ':'REFERENCE STATION / ')+(currentCampusZone()||'UNKNOWN').toUpperCase();}positionPanels();}
      if(!placed&&xrPresentation!=='ar'){
        room.position.copy(head).setY(global.PulmoXRRecovery.floorY({floorGranted:trackedFloor,headY:head.y}));
        const center=head.clone().addScaledVector(forward,1.5);
        plinth.position.x=center.x-head.x;plinth.position.z=center.z-head.z;
        frameGroup();if(campusActive){plinth.visible=false;worldMenu.visible=true;menuPage='primary';actionHitbox=panelLayouts.primary;grabFeedback='SCIENTIFIC HUB / OPEN LABORATORY STATIONS';hostedRoomSync(false);openCampusScience();}
      }
      if(xrPresentation==='ar'){
        if(time-environmentLast>500){environmentLast=time;environmentEvidence=upgrade.observeEnvironment(frame);}
        const hit=mrPlacement.scan(frame,rBro.xr.getReferenceSpace());
        if(!placed)mrQuality.observe(hit?.point?[hit.point.x,hit.point.y,hit.point.z]:null);
        mrReticle.visible=Boolean(hit?.kind==='candidate'&&!placed);
        if(hit?.kind==='candidate')
          mrReticle.position.set(hit.point.x,hit.point.y+.006,hit.point.z);
        if(hit?.kind==='placed'){
          mrReticle.visible=false;
          placeOnMRSurface(hit.point);
        }else if(hit?.kind==='anchor-delta'&&placed&&!mrAnchorFault){
          const delta=hit.delta;
          if([delta.x,delta.y,delta.z].every(Number.isFinite)&&
             Math.hypot(delta.x,delta.y,delta.z)<.15){
            mGrp.position.add(new THREE.Vector3(delta.x,delta.y,delta.z));
            mGrp.updateWorldMatrix(true,false);
          }else{mrAnchorFault=true;release(0);release(1);scope.velocity=0;grabFeedback='MR ANCHOR DISCONTINUITY / REPOSITION REQUIRED';paint();}
        }
        if(!placed&&viewerValid&&!mrMenuPositioned){
          positionPanels();
          worldMenu.position.copy(head).addScaledVector(forward,.86).add(new THREE.Vector3(0,-.12,0));
          worldMenu.lookAt(head);worldMenu.updateWorldMatrix(true,false);
          mrMenuPositioned=true;
        }
      }
      const dt=lastFrame?Math.min(.05,Math.max(0,(time-lastFrame)/1000)):.016;lastFrame=time;
      replay.tick(time); // Non-actuating, local measured trace playback.
      if(menuPage==='measured'&&worldMenu.visible)measuredReplay.tick(time);else if(measuredReplay.snapshot().playing)measuredReplay.pause(time);
      updateControllerRecovery(frame);observeCalibration(frame);updatePatientStation();
      if(campusActive&&!campusPending){const z=currentCampusZone();if(z!==campusLastZone){campusLastZone=z;campusBench=null;campusScienceError=null;if(patientData.hostedCampusControls){release(0);release(1);hostedRoomSync(true);if(mode==='anatomy')openCampusScience();}else if(mode==='anatomy'&&menuPage.endsWith('-science'))openCampusScience();}if(mode==='procedure'&&!patientMotionAllowed()){scope.velocity=0;if(physicalControl?.snapshot().armed)physicalControl.stop('OUTSIDE_INTERVENTION_ZONE');}}
      poll(dt);
      if(analogChangedAt&&!grab.some(Boolean)&&performance.now()-analogChangedAt>380)
        finishViewChange();
      updateTrackedHands(frame);refreshProcedureInput();if(queuedProcedureAction){const q=queuedProcedureAction;queuedProcedureAction=null;drainingProcedureAction=true;try{activate(q.action,q.inputSource,q.inputOwner);}finally{drainingProcedureAction=false;}}updateAlignment(time);if(benchmark.running()&&(menuPage!=='hmi-benchmark'||!worldMenu.visible||mode!=='anatomy'))benchmark.finish(performance.now(),'workspace-changed');if(benchmark.running()){const b=benchmark.current();benchmark.observe(b.source==='controller-ray'?currentControllerPose[b.owner]:handSeen[b.owner]&&(b.source!=='hand-ray'||handRayFresh[b.owner]));}updateEmbodiedBody(frame);updateSummon();updateGrab();updateExamVisual();if(examCapture.current()&&menuPage==='exam-equipment'&&time-examPaintAt>120){examPaintAt=time;paint();}for(let i=0;i<2;i++){const anchor=handAnchors[i],marker=contactMarkers[i];if(anchor&&grabSource[i]==='hand'&&mode==='anatomy'){anchor.mesh.updateWorldMatrix(true,false);marker.position.copy(anchor.mesh.localToWorld(anchor.local.clone()));marker.visible=true;}else marker.visible=false;}updatePanelEdit(dt);updateSteering();
      if(mode==='procedure'&&xrPresentation==='vr')guidePlane.visible=false;compactDock.visible=active&&viewerValid&&!worldMenu.visible;
      updateToolProxy();updateVideoScope(frame,dt);updatePointerAim(time);
      for(const surface of [mainSpatialSurface,railSurface,guideSpatialSurface,monitorControlSurface,ebusControlSurface])surface.update(hoverPanels,time);sampleVisualGeometry(time);
      // The identical SI-unit R3 solver used in the research laboratory;
      // explicitly reference-only, never CT-fitted or mesh-deforming.
      if(getMeshMode()==='reference'&&global.PulmoXRReferencePhysics?.step){
        try{physicsSnapshot=global.PulmoXRReferencePhysics.step(dt);physicsError=null}
        catch(error){physicsSnapshot=null;physicsError=String(error?.message||error).slice(0,140)}
      }else physicsSnapshot=null;
      // Only a calibrated, live, local device can request simulator motion.
      // Left grip is a dead-man; no replay, no hardware write, no patient input.
      if(physicalControl?.snapshot().armed&&(!patientMotionAllowed()||accessoryDeployed()||ebusProbe.snapshot().mode!=='off'))physicalControl.stop('ACCESSORY_DEPLOYED');
      if(physicalControl?.snapshot().armed&&panelEdit)physicalControl.stop('WINDOW_EDIT');
      if(physicalControl?.snapshot().armed){
        scope.velocity=0;scopeSteering=null;
        const deadman=trackedLeftGrip(frame);
        const length=pathCurves[scope.segId]?.getLength()*getMmPerSceneUnit();
        const command=physicalControl.step({now:performance.now(),deadman,
          reference:getMeshMode()==='reference',procedure:mode==='procedure',
          visible:viewerValid&&xrPresentation==='vr',
          connected:serialInput?.status().state==='ACQUIRING',
          segmentLengthMm:length,deflectionMax:CFG.deflMax});
        if(command){
          scope.roll+=command.rollRad;
          scope.deflH=safe(-1,1,scope.deflH+command.tipH);
          scope.deflV=safe(-1,1,scope.deflV+command.tipV);
          if(command.insertionT>0)advance(command.insertionT);
          else if(command.insertionT<0)retract(-command.insertionT);
        }
      }
      // Advance the ORIGINAL medical procedure engine on XR time, not
      // tab requestAnimationFrame, which can be throttled in a headset.
      if(mode==='procedure'&&!accessoryDeployed()&&!probeLocked()&&Math.abs(scope.velocity)>.0001){
        const step=Math.min(1.5,Math.max(.1,dt*60));
        const distance=scope.velocity*step;
        if(distance>0)advance(distance);else retract(-distance);
        scope.velocity*=Math.pow(scope.velocityDecay,step);
      }
      motionEvidence=respiratoryMotion.step(null,false,dt);
      if(mode==='procedure'&&getMeshMode()==='reference'&&viewerValid)couplingEvidence.step(physicsSnapshot,motionEvidence,dt);
      ctx.setReferenceMotion?.(motionEvidence.scale,[routeOverlay,insertedShaft.mesh]);
      updateScope();updateRouteOverlay();updateEBUSAssembly();updateRadial(time);updateProcedureTowers();updateSection();
      if(mode==='procedure'&&accessoryDeployed()&&time-accessoryLast>100){accessoryLast=time;const state=channel.snapshot();accessoryEvidence=checkAccessory(state.extensionMm,state.jawsOpen);if(!accessoryEvidence.allowed){scope.velocity=0;grabFeedback='REFERENCE ACCESSORY INTERFERENCE / RETRACT';}}
      if(mode==='procedure'&&getMeshMode()==='reference')regionalEvidence.step(physicsSnapshot);else regionalEvidence.suspend();
      updateRegionalOverlay(time);
      if(mode==='procedure'&&getMeshMode()==='reference')shaftEvidence=insertedShaft.update({timeMs:time,segments:SEG_MAP,curves:pathCurves,id:scope.segId,t:scope.t,diameterMm:getScopeDiameterMm(),mmPerUnit:getMmPerSceneUnit(),field:ctx.getLumenField?.()});
      else insertedShaft.hide();
      registrationEvidence=registrationObserver.step({tracked:viewerValid&&mode==='procedure'&&getMeshMode()==='reference',timeMs:time,positionMm:scope.pos.toArray().map(v=>v*getMmPerSceneUnit())});
      contactEvidence=global.PulmoXRContactInterface.evaluate({shaft:shaftEvidence,reference:getMeshMode()==='reference',tracking:viewerValid,procedure:mode==='procedure'});
      observeProcedureTrial(time);
      contactProxy=mode==='procedure'&&getMeshMode()==='reference'?upgrade.contactEstimate(shaftEvidence.minMarginMm,getScopeDiameterMm()):upgrade.contactEstimate(null,null);
      updateHapticLab(frame,time);observeRecording(frame,time);tickReview(time);
      procedureMetrics.observe({timeMs:time,procedure:mode==='procedure',reference:getMeshMode()==='reference',tracking:viewerValid,segmentId:scope.segId,t:scope.t,positionMm:scope.pos.toArray().map(v=>v*getMmPerSceneUnit()),shaftState:shaftEvidence.state});
      if(time-lastPanelUpdate>440){lastPanelUpdate=time;paint();if(campusActive&&patientData.hostedCampusControls){hostedRoomSync(false);}else if(campusActive&&campus?.updateAnatomy){let q=null;if(mode==='anatomy'&&currentCampusZone()==='anatomy'){try{q=campusScience.morphometry(SEGS,pathCurves,getMmPerSceneUnit(),campusMorphIndex);}catch(e){q=null;}}campus.updateAnatomy(q);campus.updatePhysiology?.(mode==='anatomy'&&currentCampusZone()==='physiology'?campusScience.physiology(physicsSnapshot):null);campus.updateEngineering?.(mode==='anatomy'&&currentCampusZone()==='engineering'&&!campusScienceError?campusBench:null);campus.updateHub?.({active:campusActive,tracking:viewerValid,zone:currentCampusZone(),transfers:campusTransfers});}}
      let monitorCpuMs=0;
      const beforeVideoState=monitorStatus;
      if(mode==='procedure'){
        const monitorStarted=performance.now(),beforeStatus=monitorStatus,
          beforeFrames=monitorFrames;
        captureFeed(time);monitorCpuMs=performance.now()-monitorStarted;
        if(beforeStatus!=='unavailable'&&monitorStatus==='unavailable')
          health.event('monitorUnavailable');
        // Only consider actual offscreen source renders, not skipped frames.
        // This is the measured CPU submission cost, never GPU frame time.
        if(monitorStatus==='live'&&monitorFrames>beforeFrames){
          const recommended=monitorBudget.note(monitorCpuMs,Math.max(videoIntervalFloor,station.snapshot().capture.intervalMs));
          if(recommended){
            videoIntervalFloor=recommended;
            grabFeedback='VIDEO FRAME RATE ADAPTED / RESOLUTION RETAINED';
            paint();
          }
        }
      }
      // Native compositor gets only the original source render target.
      // The mesh remains visible until a real XR subimage copy succeeds.
      // Native copies raw source pixels; retain the processed mesh when optical response is selected.
      const videoFresh=liveVideo.snapshot(time).fresh;
      if(mode==='procedure'&&(time-videoChromeAt>=250||beforeVideoState!==monitorStatus||lastVideoFresh!==videoFresh)){videoChromeAt=time;lastVideoFresh=videoFresh;paintMonitorChrome();}
      const useProcessedOptics=Boolean(opticalResponse&&opticsEnabled);
      monitorImage.material=useProcessedOptics?opticalResponse.material:rawMonitorMaterial;
      const nativeVisible=mode==='procedure'&&videoFresh&&monitorStatus==='live'&&xrPresentation==='vr'&&deviceLab.allowNativeDisplay({opticsActive:useProcessedOptics,radialEnabled,nativeOptIn:nativeLayersOptIn});
      const p=monitorImage.getWorldPosition(new THREE.Vector3());
      const q=monitorImage.getWorldQuaternion(new THREE.Quaternion());
      const nativeActive=nativeQuad?.update({renderer:rBro,frame,target:scopeTarget,
        space:rBro.xr.getReferenceSpace(),position:{x:p.x,y:p.y,z:p.z},
        orientation:{x:q.x,y:q.y,z:q.z,w:q.w},visible:nativeVisible});
      // If a previously successful render is merely stale, keep the last source image visibly marked PAUSED / STALE. A failed render may have overwritten it, so do not display on error.
      monitorImage.visible=mode==='procedure'&&monitorPresentation(monitorStatus,videoFresh,liveVideo.snapshot(time).ageMs,nativeActive).imageVisible;
      if(campus&&!patientData.hostedCampusControls)campus.updateIntervention?.({active:campusActive,zone:currentCampusZone(),mode,tracking:viewerValid,fresh:videoFresh,status:monitorStatus,frames:monitorFrames,patient:Boolean(patientReturn),shaft:shaftEvidence.state,primaryMonitorOnly:xrPresentation==='vr'&&mode==='procedure'},xrPresentation==='vr'&&mode==='procedure'?null:monitorImage.material);
      // Stereoscopic source render. CPU call time is NOT a GPU timing.
      const renderStarted=performance.now();
      try{rBro.render(scene,vrCam)}
      finally{health.endFrame({renderMs:performance.now()-renderStarted,
        monitorMs:monitorCpuMs})}
    });
  });
  rBro.xr.addEventListener('sessionend',()=>{
    // Finish isolated tasks before restoring desktop visibility and source transforms.
    if(alignment.running())finishAlignment('session-ended');if(procedureTrial.running())stopProcedureTrial('session-ended');if(benchmark.running())benchmark.finish(performance.now(),'session-ended');
    measuredReplay.pause(performance.now());
    if(localRecording.snapshot().running){stopRecording('SESSION_ENDED');const packet=localRecording.packet();if(packet)loadRecordedReview(packet);}else stopLocalShare();reviewPlaying=false;if(localRecording.snapshot().sampleCount)motionStatus.textContent='Recorded '+localRecording.snapshot().sampleCount+' samples · ready for export';
    hapticDryRun.stop('SESSION_ENDED');hapticFinal={contact:hapticEvidence,cues:cueEngine.snapshot(),sensor:sensorObserver.snapshot(performance.now()),dryRun:hapticDryRun.snapshot()};resetHapticContext();
    spatialFinal={...spatialCal.snapshot(),benchAligned,occlusion:planeMask.snapshot()};clearSpatialCalibration();planeMaskEnabled=false;
    // Snapshot before restoring the original desktop scene scale.
    endedXRGeometry={
      modelSpanM:boundsCache?+(modelExtent()*mGrp.scale.x).toFixed(3):null,
      scaleMode,scaleClamps,workspaceClamps,
      finalGrabStatus:grabFeedback,
      stagePresentation:stage.snapshot(),architecture:laboratory.snapshot(),
      presentationOptimization:uiPaintCache.snapshot(),
      xrFoveation:qualityStatus,
      sessionType:xrPresentation==='ar'?'immersive-ar':'immersive-vr',
      procedureGuide:{visible:Boolean(guidePlane?.visible),presentation:xrPresentation==='vr'?'INTEGRATED_CONSOLE':'SEPARATE_REFERENCE_GUIDE',step:guideStep,actions:guideActions},
      procedureStation:station.snapshot(),
      nativeQuadEvidence:nativeQuad?.snapshot()||null,
      xrCapabilityEvidence:xrCapabilities.snapshot(),
      mrPlacementEvidence:mrPlacement.snapshot(),
      instrumentInputs:{tipH:scope.deflH,tipV:scope.deflV,shaftRollRad:scope.roll},
      controllerActions:{...attempts},
      viewHistory:viewHistory.status(),pivotMode,axisMode,
      orientationLocked,spatialCT:ctSpatial?.snapshot()||null
    };
    examFinal=examSnapshot();examCapture.end();clearCaliper();examVisual.visible=false;examDeck.group.visible=false;
    regionalEvidenceFinal=regionalEvidence.snapshot();stopPanelEdit();panelPinned.clear();if(regionalOverlay)regionalOverlay.visible=false;regionalDisplay=false;
    motionReport={...motionEvidence};ctx.setReferenceMotion?.(1);ebusProbe.reset();probeGrip.reset();ebusVisual.hide();radialEnabled=false;radialPanel.visible=false;ebusScreen.visible=false;endoscopyTower.hide();ultrasoundTower.hide();monitorImage.scale.setScalar(1);monitorImage.position.x=0;
    // Capture status before disposal; no raw room/headset coordinates.
    if(inspectMode)setInspection(false);
    opticalIndex=0;ctx.setEndoscopeLighting?.(opticalModes[0].gain,opticalModes[0].glare);
    nativeQuad?.reset();
    if(physicalControl?.snapshot().armed)physicalControl.stop('XR_SESSION_ENDED');
    mrPlacement.reset();
    mrReticle.visible=false;
    replay.pause(performance.now());
    insertedShaft.hide();channel.reset();accessory.group.visible=false;
    toolProxyOverlay.visible=false;toolProxy.reset();videoScope.group.visible=false;shaftClutch.reset();clutchAxis=null;clutchHeld=false;
    xrCapabilities.end();
    procedureMetrics.suspend();health.end();reportButton.style.display='block';
    active=false;launchDock.hidden=false;rBro.setAnimationLoop(null);rBro.xr.setReferenceSpace?.(null);workspaceRelayout=false;travelMode=false;resetTravelGates();handGrasped.fill(false);scope.velocity=0;
    camScope.fov=originalScopeFov;camScope.updateProjectionMatrix();
    if(ctSpatial){ctSpatial.dispose();ctSpatial=null;}
    leavePatientStation();campusActive=false;campusPending=false;campusBench=null;campusScienceError=null;campusLastZone=null;if(campus){campus.group.visible=false;campus.updateHosted?.(null);campus.updateAnatomy?.(null);campus.updatePhysiology?.(null);campus.updateEngineering?.(null);campus.updateIntervention?.(null);campus.updateHub?.(null);}plinth.visible=true;worldMenu.visible=false;compactDock.visible=false;scopeScreen.visible=false;room.visible=false;routeOverlay.visible=false;
    mGrp.visible=originalModelVisibility;
    if(guidePlane)guidePlane.visible=false;
    // Restore the exact pre-session desktop scene and renderer blend state.
    scene.background=backgroundBeforeXR;scene.fog=fogBeforeXR;
    for(const [o,visible] of mrHidden)o.visible=visible;mrHidden=[];
    embodiment.reset();resetEmbodiedGrip();handSamples={};handMenuBlocked={left:false,right:false};
    if(clearBeforeXR)rBro.setClearColor(clearBeforeXR,clearAlphaBeforeXR);
    xrPresentation='vr';
    if(saved){
      mGrp.position.copy(saved.position);mGrp.quaternion.copy(saved.quaternion);
      mGrp.scale.copy(saved.scale);setExtIdle(saved.extIdle);
    }
    for(let i=0;i<2;i++)grab[i]=null;
    grabSource.fill(null);handSeen.fill(false);handPinched.fill(false);resetHandIntent();
    contactMarkers.forEach(m=>m.visible=false);
    summonGeneration++;summonTween=null;gesture=null;scopeSteering=null;
    laserLines.forEach(line=>{if(line)line.visible=false});
    laserTips.forEach(tip=>{if(tip)tip.visible=false});
    controllerSources.fill(null);controllerSide.fill(null);
    squeezeHeld.fill(false);aimTargets.fill(null);hoverPanels.fill(null);
    placed=false;viewerValid=false;
    button.textContent='ENTER PROCEDURAL XR';
    arButton.textContent='ENTER MR · PASSTHROUGH PREVIEW';
    syncTraceButton();inputStatusRefresh();
    onResize();
  });
  paint();
  const diagnostics=()=>({source:'original-pneumovr-scene',modelRole:getMeshMode(),
    mode,active,placed,viewerValid,monitor:scopeScreen.visible,
    quantitativeProcedure:procedureMetrics.snapshot(),
    originalSegments:SEGS.length,scopeBranch:scope.segId,clinicalMode:getClinMode(),
    scopeSteeringActive:Boolean(scopeSteering),
    physiologicalFidelity:global.PulmoXRFidelity.capabilities(),referenceMotion:scope.motionEvidence||null,referenceShaftCertificate:shaftEvidence.certificate||null,junctionOrientationTransport:Boolean(scope.junctionPose),
    monitorSource:'same-renderer-offscreen',monitorStatus,monitorFrames,monitorError,sourceVideo:liveVideo.snapshot(videoClock),
    opticalDisplay:depthOpticsAvailable&&opticsEnabled?'PROCESSED_MESH':'RAW_SOURCE',
    monitorRetryFailures:monitorFailures,monitorRecoveries,
    videoBudget:monitorBudget.snapshot(),
    clinicalAndPhysicalReview:'EXTERNAL_EVIDENCE_REQUIRED_LOCAL_VALIDATION_LAB',
    monitorResolution:[scopeTarget.width,scopeTarget.height],
    physicalInstrumentBench:physicalBench?.snapshot(performance.now())||null,
    procedureStation:station.snapshot(),
    XR17CDisplayPath:displayPath.snapshot(),
    nativeQuadEvidence:endedXRGeometry?.nativeQuadEvidence||nativeQuad?.snapshot()||null,
    calibratedSimulatorInput:physicalControl?.snapshot()||null,
    XR17CInstrumentTrace:traceSummary(),
    XR17CTrackedControllerProxy:toolProxy.snapshot(),
    instrumentInputs:{tipH:scope.deflH,tipV:scope.deflV,shaftRollRad:scope.roll},
    contact:lastContact,grabFeedback,grabAttempts:{...attempts},
    activeControllerSides:controllerSide.slice(),
    menuHoverActions:hoverPanels.slice(),
    spatialMenuVisible:Boolean(worldMenu.visible),
    proceduralEquipment:{endoscopy:endoscopyTower.snapshot(),ultrasound:ultrasoundTower.snapshot(),independentEBUSDisplay:true,primaryImagePreserved:true,hardwareControl:false},
    interactionRecovery:{controller:inputRecovery.map(x=>x.snapshot()),floor:trackedFloor?'RUNTIME_LOCAL_FLOOR':'ESTIMATED_FLOOR',physicalAcceptance:false},
    spatialInterface:{main:mainSpatialSurface.snapshot(),guide:guideSpatialSurface.snapshot(),rail:railSurface.snapshot(),monitor:{depthM:monitorHousing.depthM,videoUnchanged:monitorHousing.videoUnchanged,ventCount:monitorHousing.ventCount,beveledChassis:monitorHousing.beveledChassis},laboratory:laboratory.snapshot(),monitorControls:monitorControlSurface.snapshot(),readingMode,monitorFocus,visualEvidence,composition:compositionEvidence,presentationOptimization:uiPaintCache.snapshot()},
    patientStation:{...patientStation.snapshot(),operatorZone:patientZone},
    spatialCalibration:spatialFinal||{...spatialCal.snapshot(),benchAligned,occlusion:planeMask.snapshot()},
    roomShellVisible:Boolean(room.visible),referenceCampus:{active:campusActive,station:campusActive?campus.G.zone(campusLocal()):null,transfers:campusTransfers,privateCaseTransferred:false,singleRenderer:true},
    stagePresentation:stage.snapshot(),xrFoveation:qualityStatus,
    xrPresentation,
    mrPlacementEvidence:mrPlacement.snapshot(),
    xrCapabilityEvidence:xrCapabilities.snapshot(),
    procedureGuideVisible:Boolean(guidePlane?.visible),
    viewHistory:viewHistory.status(),pivotMode,axisMode,
    orientationLocked,spatialCT:ctSpatial?.snapshot()||null,
    scienceIntegrity:scienceSnapshot(),
    A4SourceProcedureStatus:getMeshMode()==='patient'
      ?'BLOCKED_NO_VERIFIED_CT_AIRWAY':'ORIGINAL_PROCEDURAL_REFERENCE_ONLY',
    panelPage:menuPage,
    worldSpaceSpanM:boundsCache?+(modelExtent()*mGrp.scale.x).toFixed(3):null,
    scaleClampEvents:scaleClamps,workspaceClampEvents:workspaceClamps,
    hoverStatus:aimTargets.map(t=>t?{hit:t.hit,reason:t.reason,distanceM:t.distanceM}:null),
    summonActive:Boolean(summonTween),
    handTracking:handSeen.slice(),grabSources:grabSource.slice(),handInteraction:handIntent.map((g,i)=>({tracking:g.snapshot(),touch:handTouch[i].snapshot()})),
    physics:physicsSnapshot,physicsError,
    sessionHealth:health.snapshot(),
    referencePhysicsStatus:global.PulmoXRReferencePhysicsStatus||'not-loaded',
    referenceFocus:getReferenceFocus?.()||null,
    sourceAudit:getPatientAudit?.()||null,
    scaleMode,sourceScaleEligible:Boolean(getPatientAudit?.()?.sourceScaleEligible),
    clearance:clearanceState(),
    originalPathologyCount:Object.keys(ctx.pathoMeshes||{}).length,
    originalAnatomyMeshes:getAnatomyMeshes().length});
  global.pulmoProceduralXRDebug=diagnostics;
  function refreshHostedSource(){if(!active||!patientData.hostedCampusControls)return false;release(0);release(1);if(inspectMode)setInspection(false);summonGeneration++;summonTween=null;gesture=null;boundsCache=null;viewHistory.clear?.();menuPage='hosted-stations';actionHitbox=panelLayouts[menuPage];hostedDestination=patientData.hostedCampusControls.snapshot().routeId;if(campusActive){hostedRoomSync(true);openCampusScience();}else frameGroup();grabFeedback='CASE STATION LOADED / RESEARCH ONLY';paint();return true;}
  return {button,diagnostics,refreshHostedSource};
}
global.PulmoImmersiveXR={install};
})(window);
